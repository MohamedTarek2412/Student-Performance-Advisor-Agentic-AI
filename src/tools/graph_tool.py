"""Neo4j knowledge-graph tool: educational prerequisite / resource / relationship queries.

Independent of LangChain/LangGraph. Public API (all return the {status, data, error} envelope):
    check_connection()                              verify Neo4j is reachable
    initialize_graph(namespace, reset)              constraints + idempotent MERGE seed
    get_graph_schema(namespace)                     node/relationship types, directions, live counts
    find_prerequisites(topic, max_depth)            what to learn BEFORE a topic
    find_dependent_topics(topic, max_depth)         what a topic unlocks
    find_related_topics(topic, ...)                 RELATED_TO neighbours (+ optional same-subject)
    find_learning_resources(topic, level, type)     RECOMMENDS resources, ranked
    find_topics_covered(name)                       topics of a subject or course
    search_graph(query, node_types)                 keyword search over node names/descriptions

Schema (see data/graph/sample_graph.cypher; arrows give direction):
    (Course)-[:HAS_SUBJECT]->(Subject)-[:CONTAINS_TOPIC]->(Topic)
    (Topic)-[:PREREQUISITE_OF]->(Topic)       A->B: learn A before B
    (Topic)-[:RELATED_TO]->(Topic)            stored once, queried as undirected
    (Topic)-[:TEACHES]->(Skill)
    (Topic)-[:RECOMMENDS {rank}]->(LearningResource)

Safety
  * Only predefined, parameterized Cypher is ever executed; user text is passed as parameters
    and never concatenated into a query. Labels come from a whitelist, never from user input.
  * Traversal depth is validated (1..MAX_DEPTH) and capped inside every variable-length pattern.
  * Every node carries a `namespace` property; every query filters on it, so the demo graph and
    the tests share one Community-edition database without touching each other's data.
"""
from __future__ import annotations

import atexit
import difflib
import re
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from neo4j import Driver, GraphDatabase, NotificationDisabledClassification, RoutingControl
from neo4j.exceptions import AuthError, ConfigurationError, Neo4jError, ServiceUnavailable, SessionExpired

from src import config, timing
from src.logging_utils import get_logger
from src.schemas import ToolResult, error, ok

logger = get_logger(__name__)

MAX_DEPTH = 6            # also hard-coded in the *1..6 patterns below
DEFAULT_DEPTH = 3
MAX_LIMIT = 50
MAX_SCOPE_LIMIT = 200
MAX_TEXT = 200
VALID_SCHEMES = ("bolt", "neo4j", "bolt+s", "neo4j+s", "bolt+ssc", "neo4j+ssc")
NODE_LABELS = ["Course", "Subject", "Topic", "Skill", "LearningResource"]
ID_PREFIX = {"Topic": "topic-", "Subject": "subject-", "Course": "course-"}
NAMESPACE_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")

SCHEMA = {
    "node_types": {
        "Course": {"properties": ["id", "name", "level", "description"], "meaning": "A named course made of subjects"},
        "Subject": {"properties": ["id", "name", "description"], "meaning": "A subject area within a course"},
        "Topic": {"properties": ["id", "name", "difficulty (1-5)", "description"], "meaning": "A unit of knowledge"},
        "Skill": {"properties": ["id", "name", "description"], "meaning": "A capability that topics build"},
        "LearningResource": {"properties": ["id", "name", "type", "level", "estimated_hours"],
                             "meaning": "A tutorial, reading, exercise set or project (placeholder titles)"},
    },
    "common_properties": ["uid (unique '<namespace>|<id>')", "namespace", "name_key (lower-case name)", "sample (true)"],
    "relationships": {
        "HAS_SUBJECT": {"from": "Course", "to": "Subject", "meaning": "the course includes the subject"},
        "CONTAINS_TOPIC": {"from": "Subject", "to": "Topic", "meaning": "the subject contains the topic"},
        "PREREQUISITE_OF": {"from": "Topic", "to": "Topic", "meaning": "(A)-[:PREREQUISITE_OF]->(B): learn A before B"},
        "RELATED_TO": {"from": "Topic", "to": "Topic", "meaning": "topics closely connected; stored once, treated as undirected"},
        "TEACHES": {"from": "Topic", "to": "Skill", "meaning": "studying the topic builds the skill"},
        "RECOMMENDS": {"from": "Topic", "to": "LearningResource", "properties": ["rank (1 = primary)"],
                       "meaning": "the topic recommends the resource"},
    },
}


# ----------------------------------------------------------------------------- errors / settings
class GraphError(Exception):
    """A tool-level failure with a stable machine-readable `code`."""

    def __init__(self, code: str, message: str, data: dict | None = None):
        super().__init__(message)
        self.code = code
        self.data = data


@dataclass(frozen=True)
class Neo4jSettings:
    uri: str
    user: str
    password: str = ""
    database: str = "neo4j"

    @classmethod
    def from_config(cls) -> "Neo4jSettings":
        return cls(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD, config.NEO4J_DATABASE)

    def validate(self) -> None:
        scheme = self.uri.split("://", 1)[0] if isinstance(self.uri, str) and "://" in self.uri else ""
        if scheme not in VALID_SCHEMES:
            raise GraphError("invalid_config", f"NEO4J_URI must start with one of {VALID_SCHEMES} (got {self.uri!r})")
        if not isinstance(self.user, str) or not self.user.strip():
            raise GraphError("invalid_config", "NEO4J_USER is empty")
        if not isinstance(self.password, str) or not self.password:
            raise GraphError("invalid_config", "NEO4J_PASSWORD is empty; set it in .env")
        if not isinstance(self.database, str) or not self.database.strip():
            raise GraphError("invalid_config", "NEO4J_DATABASE is empty")

    def __repr__(self) -> str:  # never print the password
        return f"Neo4jSettings(uri={self.uri!r}, user={self.user!r}, database={self.database!r})"


_DRIVERS: dict[Neo4jSettings, Driver] = {}


def get_driver(settings: Neo4jSettings) -> Driver:
    """One verified driver per settings, created lazily and closed at interpreter exit."""
    settings.validate()
    drv = _DRIVERS.get(settings)
    if drv is not None:
        return drv
    try:
        drv = GraphDatabase.driver(
            settings.uri, auth=(settings.user, settings.password), connection_timeout=5,
            max_transaction_retry_time=2.0,
            # "unknown property" hints fire for a not-yet-seeded namespace; they are expected noise
            notifications_disabled_classifications=[NotificationDisabledClassification.UNRECOGNIZED])
        drv.verify_connectivity()
    except Exception as exc:
        try:
            drv.close()  # type: ignore[possibly-undefined]
        except Exception:
            pass
        raise _map_exception(exc, settings) from exc
    _DRIVERS[settings] = drv
    return drv


def close_drivers() -> None:
    for drv in list(_DRIVERS.values()):
        try:
            drv.close()
        except Exception:
            pass
    _DRIVERS.clear()


atexit.register(close_drivers)


def _map_exception(exc: Exception, settings: Neo4jSettings | None = None) -> GraphError:
    where = f" at {settings.uri}" if settings else ""
    if isinstance(exc, GraphError):
        return exc
    if isinstance(exc, AuthError):
        return GraphError("neo4j_auth_failed", f"Neo4j rejected the credentials{where}; check NEO4J_USER/NEO4J_PASSWORD")
    if isinstance(exc, (ServiceUnavailable, SessionExpired, ConnectionError, OSError)):
        return GraphError("neo4j_unavailable", f"cannot reach Neo4j{where}; is it running? (docker compose up -d)")
    if isinstance(exc, (ConfigurationError, ValueError)):
        return GraphError("invalid_config", f"invalid Neo4j configuration{where}: {exc}")
    if isinstance(exc, Neo4jError):
        return GraphError("neo4j_error", f"{exc.code}: {exc.message}")
    return GraphError("graph_error", f"{type(exc).__name__}: {exc}")


def tool(fn: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
    """Turn any GraphError / unexpected exception into a structured error envelope."""
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> ToolResult:
        try:
            return fn(*args, **kwargs)
        except GraphError as exc:
            logger.warning("%s -> %s: %s", fn.__name__, exc.code, exc)
            return error(f"{exc.code}: {exc}", exc.data)
        except Exception as exc:
            logger.exception("%s failed", fn.__name__)
            e = _map_exception(exc)
            return error(f"{e.code}: {e}")
    return wrapper


# ----------------------------------------------------------------------------- query helpers
def _read(settings: Neo4jSettings, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    drv = get_driver(settings)
    with timing.span("neo4j.query") as detail:
        try:
            records, _, _ = drv.execute_query(query, params, database_=settings.database,
                                              routing_=RoutingControl.READ)
        except Exception as exc:
            raise _map_exception(exc, settings) from exc
        detail["rows"] = len(records)
    return [r.data() for r in records]


def _write(settings: Neo4jSettings, query: str, params: dict[str, Any]) -> None:
    drv = get_driver(settings)
    try:
        drv.execute_query(query, params, database_=settings.database, routing_=RoutingControl.WRITE)
    except Exception as exc:
        raise _map_exception(exc, settings) from exc


def _ns(namespace: str | None) -> str:
    ns = namespace if namespace is not None else config.GRAPH_NAMESPACE
    if not isinstance(ns, str) or not NAMESPACE_RE.fullmatch(ns):
        raise GraphError("invalid_namespace", "namespace must be 1-40 letters, digits or underscores")
    return ns


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise GraphError(f"invalid_{what}", f"{what} must be a string")
    v = " ".join(value.split())
    if not v:
        raise GraphError(f"empty_{what}", f"{what} must not be empty")
    if len(v) > MAX_TEXT:
        raise GraphError(f"invalid_{what}", f"{what} is longer than {MAX_TEXT} characters")
    return v


def _int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise GraphError(f"invalid_{name}", f"{name} must be an integer between {lo} and {hi}")
    return value


def _optional_word(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_ -]{1,30}", value.strip()):
        raise GraphError(f"invalid_{name}", f"{name} must be a short word such as 'beginner'")
    return value.strip().lower()


# ----------------------------------------------------------------------------- Cypher (constants only)
Q_COUNT_NODES = """
MATCH (n {namespace: $ns}) UNWIND labels(n) AS label RETURN label, count(*) AS n
"""
Q_COUNT_RELS = """
MATCH (a {namespace: $ns})-[r]->(b {namespace: $ns}) RETURN type(r) AS type, count(*) AS n
"""
Q_DELETE_NAMESPACE = "MATCH (n {namespace: $ns}) DETACH DELETE n"
Q_RESOLVE = """
MATCH (n {namespace: $ns})
WHERE $label IN labels(n)
  AND (n.name_key = $key OR toLower(n.id) = $key OR toLower(n.id) = $prefix + $key)
RETURN n.uid AS uid, n.id AS id, n.name AS name
LIMIT 1
"""
Q_NAMES = """
MATCH (n {namespace: $ns}) WHERE $label IN labels(n) RETURN n.name AS name ORDER BY n.name
"""
Q_TOPIC_DETAIL = """
MATCH (t:Topic {uid: $uid})
OPTIONAL MATCH (s:Subject)-[:CONTAINS_TOPIC]->(t)
OPTIONAL MATCH (t)-[:TEACHES]->(k:Skill)
RETURN t.id AS id, t.name AS name, t.difficulty AS difficulty, t.description AS description,
       s.name AS subject, collect(DISTINCT k.name) AS skills
"""
Q_PREREQUISITES = """
MATCH (t:Topic {uid: $uid})
MATCH path = (p:Topic)-[:PREREQUISITE_OF*1..6]->(t)
WHERE length(path) <= $max_depth
WITH p, path ORDER BY length(path) ASC
WITH p, collect(path)[0] AS best
OPTIONAL MATCH (s:Subject)-[:CONTAINS_TOPIC]->(p)
RETURN p.id AS id, p.name AS name, p.difficulty AS difficulty, p.description AS description,
       s.name AS subject, length(best) AS distance, [n IN nodes(best) | n.name] AS path
ORDER BY distance DESC, name ASC
"""
Q_DEPENDENTS = """
MATCH (t:Topic {uid: $uid})
MATCH path = (t)-[:PREREQUISITE_OF*1..6]->(d:Topic)
WHERE length(path) <= $max_depth
WITH d, path ORDER BY length(path) ASC
WITH d, collect(path)[0] AS best
OPTIONAL MATCH (s:Subject)-[:CONTAINS_TOPIC]->(d)
RETURN d.id AS id, d.name AS name, d.difficulty AS difficulty, d.description AS description,
       s.name AS subject, length(best) AS distance, [n IN nodes(best) | n.name] AS path
ORDER BY distance ASC, name ASC
"""
Q_RELATED = """
MATCH (t:Topic {uid: $uid})-[:RELATED_TO]-(o:Topic)
OPTIONAL MATCH (s:Subject)-[:CONTAINS_TOPIC]->(o)
RETURN o.id AS id, o.name AS name, o.difficulty AS difficulty, o.description AS description,
       s.name AS subject, 'RELATED_TO' AS relationship
ORDER BY name ASC LIMIT $limit
"""
Q_SAME_SUBJECT = """
MATCH (s:Subject)-[:CONTAINS_TOPIC]->(t:Topic {uid: $uid})
MATCH (s)-[:CONTAINS_TOPIC]->(o:Topic) WHERE o <> t
RETURN o.id AS id, o.name AS name, o.difficulty AS difficulty, o.description AS description,
       s.name AS subject, 'SAME_SUBJECT' AS relationship
ORDER BY name ASC LIMIT $limit
"""
Q_RESOURCES = """
MATCH (t:Topic {uid: $uid})-[rec:RECOMMENDS]->(r:LearningResource)
WHERE ($level IS NULL OR r.level = $level) AND ($rtype IS NULL OR r.type = $rtype)
RETURN r.id AS id, r.name AS name, r.type AS type, r.level AS level,
       r.estimated_hours AS estimated_hours, rec.rank AS rank
ORDER BY rank ASC, name ASC LIMIT $limit
"""
Q_SUBJECT_TOPICS = """
MATCH (s:Subject {uid: $uid})-[:CONTAINS_TOPIC]->(t:Topic)
RETURN t.id AS id, t.name AS name, t.difficulty AS difficulty, t.description AS description, s.name AS subject
ORDER BY difficulty ASC, name ASC LIMIT $limit
"""
Q_COURSE_TOPICS = """
MATCH (c:Course {uid: $uid})-[:HAS_SUBJECT]->(s:Subject)-[:CONTAINS_TOPIC]->(t:Topic)
RETURN t.id AS id, t.name AS name, t.difficulty AS difficulty, t.description AS description, s.name AS subject
ORDER BY subject ASC, difficulty ASC, name ASC LIMIT $limit
"""
Q_COURSE_SUBJECTS = """
MATCH (c:Course {uid: $uid})-[:HAS_SUBJECT]->(s:Subject) RETURN s.name AS name ORDER BY name
"""
Q_SEARCH = """
MATCH (n {namespace: $ns})
WHERE any(l IN labels(n) WHERE l IN $labels)
  AND all(tok IN $tokens WHERE n.name_key CONTAINS tok OR toLower(coalesce(n.description, '')) CONTAINS tok)
WITH n, [l IN labels(n) WHERE l IN $labels][0] AS label,
     size([tok IN $tokens WHERE n.name_key CONTAINS tok]) AS name_hits
RETURN label, n.id AS id, n.name AS name, n.description AS description, n.difficulty AS difficulty,
       n.type AS type, n.level AS level, name_hits
ORDER BY name_hits DESC, label ASC, name ASC LIMIT $limit
"""
Q_CYCLES = """
MATCH p = (t:Topic {namespace: $ns})-[:PREREQUISITE_OF*1..8]->(t) RETURN count(p) AS n
"""
Q_TOPICS_WITHOUT_SUBJECT = """
MATCH (t:Topic {namespace: $ns}) WHERE NOT (:Subject)-[:CONTAINS_TOPIC]->(t) RETURN count(t) AS n
"""
Q_SERVER = "CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS version, edition"


def _resolve(settings: Neo4jSettings, label: str, text: str, ns: str) -> dict[str, Any]:
    """Find one node of `label` by name or id. Unknown -> GraphError with close-match suggestions."""
    if label not in NODE_LABELS:
        raise GraphError("graph_error", "internal: unsupported label")
    key = " ".join(text.lower().split())
    rows = _read(settings, Q_RESOLVE, {"ns": ns, "label": label, "key": key, "prefix": ID_PREFIX.get(label, "")})
    if rows:
        return rows[0]
    names = [r["name"] for r in _read(settings, Q_NAMES, {"ns": ns, "label": label})]
    what = label.lower()
    if not names:
        raise GraphError("graph_not_initialized",
                         f"the graph has no {what}s in namespace '{ns}'; run scripts/seed_graph.py")
    low = {n.lower(): n for n in names}
    close = difflib.get_close_matches(key, list(low), n=5, cutoff=0.5)
    close += [low_n for low_n in low if key in low_n and low_n not in close]
    suggestions = [low[c] for c in close][:5]
    raise GraphError(f"{what}_not_found" if label != "Topic" else "topic_not_found",
                     f"no {what} named {text!r} in the graph" + (f"; did you mean: {', '.join(suggestions)}?" if suggestions else ""),
                     {"query": text, "suggestions": suggestions})


# ----------------------------------------------------------------------------- seeding
def _split_statements(script: str) -> list[str]:
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("//")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def _counts(settings: Neo4jSettings, ns: str) -> dict[str, Any]:
    nodes = {r["label"]: r["n"] for r in _read(settings, Q_COUNT_NODES, {"ns": ns})}
    rels = {r["type"]: r["n"] for r in _read(settings, Q_COUNT_RELS, {"ns": ns})}
    return {"nodes": nodes, "relationships": rels, "total_nodes": sum(nodes.values()),
            "total_relationships": sum(rels.values())}


@tool
def check_connection(settings: Neo4jSettings | None = None) -> ToolResult:
    s = settings or Neo4jSettings.from_config()
    row = _read(s, Q_SERVER, {})[0]
    return ok({"uri": s.uri, "database": s.database, "server": f"{row['name']} {row['version']} ({row['edition']})"})


@tool
def initialize_graph(
    namespace: str | None = None,
    reset: bool = False,
    seed_file: Path | str | None = None,
    settings: Neo4jSettings | None = None,
) -> ToolResult:
    """Create constraints and MERGE-seed the sample graph. Safe to run repeatedly.

    `reset=True` first deletes only the nodes of THIS namespace; other namespaces and any
    unrelated data in the database are never touched.
    """
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    path = Path(seed_file or config.GRAPH_SEED_FILE)
    if not path.is_file():
        raise GraphError("seed_file_not_found", f"seed script not found: {path}")
    statements = _split_statements(path.read_text(encoding="utf-8"))
    if not statements:
        raise GraphError("seed_file_empty", f"no Cypher statements in {path}")
    schema_stmts = [q for q in statements if q.upper().startswith(("CREATE CONSTRAINT", "CREATE INDEX"))]
    data_stmts = [q for q in statements if q not in schema_stmts]

    drv = get_driver(s)
    for q in schema_stmts:
        _write(s, q, {})
    if reset:
        _write(s, Q_DELETE_NAMESPACE, {"ns": ns})
        logger.info("reset: deleted namespace %s", ns)
    before = _counts(s, ns)
    try:
        with drv.session(database=s.database) as session:
            def run_all(tx: Any) -> None:
                for q in data_stmts:
                    tx.run(q, ns=ns).consume()
            session.execute_write(run_all)   # one transaction: all of the seed or none of it
    except Exception as exc:
        raise _map_exception(exc, s) from exc
    after = _counts(s, ns)
    cycles = _read(s, Q_CYCLES, {"ns": ns})[0]["n"]
    orphans = _read(s, Q_TOPICS_WITHOUT_SUBJECT, {"ns": ns})[0]["n"]
    logger.info("initialize_graph ns=%s: %d nodes (+%d), %d relationships (+%d)", ns, after["total_nodes"],
                after["total_nodes"] - before["total_nodes"], after["total_relationships"],
                after["total_relationships"] - before["total_relationships"])
    return ok({
        "namespace": ns, "seed_file": str(path), "reset": reset, "sample_content": True,
        "counts_before": before, "counts_after": after,
        "created_nodes": after["total_nodes"] - before["total_nodes"],
        "created_relationships": after["total_relationships"] - before["total_relationships"],
        "integrity": {"prerequisite_cycles": cycles, "topics_without_subject": orphans},
    })


@tool
def get_graph_schema(namespace: str | None = None, settings: Neo4jSettings | None = None) -> ToolResult:
    ns = _ns(namespace)
    c = _counts(settings or Neo4jSettings.from_config(), ns)
    if c["total_nodes"] == 0:
        raise GraphError("graph_not_initialized", f"namespace '{ns}' is empty; run scripts/seed_graph.py")
    node_types = {k: {**v, "count": c["nodes"].get(k, 0)} for k, v in SCHEMA["node_types"].items()}
    rels = {k: {**v, "count": c["relationships"].get(k, 0)} for k, v in SCHEMA["relationships"].items()}
    return ok({"namespace": ns, "node_types": node_types, "common_properties": SCHEMA["common_properties"],
               "relationships": rels, "total_nodes": c["total_nodes"],
               "total_relationships": c["total_relationships"],
               "note": "Sample demonstration content, not an authoritative curriculum."})


# ----------------------------------------------------------------------------- queries
def _topic_context(s: Neo4jSettings, uid: str) -> dict[str, Any]:
    return _read(s, Q_TOPIC_DETAIL, {"uid": uid})[0]


def _topic_note(topic: dict[str, Any], what: str, n: int, depth: int | None = None) -> dict[str, Any]:
    """The topic is resolved BEFORE the relationship query runs, so a result that carries `topic` always means the topic
    exists. `n_results` counts relationships (`what`), never topics; an empty list means "none returned", not "no such
    topic" (that case is the `topic_not_found` error). These two keys say so in words for the model, the log and the UI."""
    where = f" within depth {depth}" if depth else ""
    name = topic.get("name")
    text = (f"The topic '{name}' exists in the graph. No {what} were returned{where}." if n == 0
            else f"The topic '{name}' exists in the graph; {n} {what} returned{where}.")
    return {"topic_found": True, "topic_note": text}


def _traverse(query: str, topic: Any, max_depth: Any, namespace: str | None, settings: Neo4jSettings | None,
              key: str) -> ToolResult:
    text = _text(topic, "topic")
    depth = _int(max_depth, "max_depth", 1, MAX_DEPTH)
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    node = _resolve(s, "Topic", text, ns)
    rows = _read(s, query, {"uid": node["uid"], "max_depth": depth})
    for r in rows:
        r["direct"] = r["distance"] == 1
    logger.info("%s topic=%r depth=%d -> %d topics", key, node["name"], depth, len(rows))
    ctx = _topic_context(s, node["uid"])
    what = {"prerequisites": "prerequisite relationships", "dependents": "dependent topics"}.get(key, key)
    return ok({"topic": ctx, "max_depth": depth, "n_results": len(rows), key: rows, **_topic_note(ctx, what, len(rows), depth)})


@tool
def find_prerequisites(topic: str, max_depth: int = DEFAULT_DEPTH, namespace: str | None = None,
                       settings: Neo4jSettings | None = None) -> ToolResult:
    """Topics to learn BEFORE `topic`, farthest (most foundational) first, each with the shortest
    prerequisite path and its distance (1 = direct prerequisite)."""
    return _traverse(Q_PREREQUISITES, topic, max_depth, namespace, settings, "prerequisites")


@tool
def find_dependent_topics(topic: str, max_depth: int = DEFAULT_DEPTH, namespace: str | None = None,
                          settings: Neo4jSettings | None = None) -> ToolResult:
    """Topics that DEPEND on `topic` (what it unlocks), nearest first."""
    return _traverse(Q_DEPENDENTS, topic, max_depth, namespace, settings, "dependents")


@tool
def find_related_topics(topic: str, limit: int = 10, include_same_subject: bool = False,
                        namespace: str | None = None, settings: Neo4jSettings | None = None) -> ToolResult:
    text = _text(topic, "topic")
    lim = _int(limit, "limit", 1, MAX_LIMIT)
    if not isinstance(include_same_subject, bool):
        raise GraphError("invalid_include_same_subject", "include_same_subject must be a boolean")
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    node = _resolve(s, "Topic", text, ns)
    rows = _read(s, Q_RELATED, {"uid": node["uid"], "limit": lim})
    if include_same_subject:
        seen = {r["id"] for r in rows}
        rows += [r for r in _read(s, Q_SAME_SUBJECT, {"uid": node["uid"], "limit": lim}) if r["id"] not in seen]
        rows = rows[:lim]
    logger.info("related topic=%r -> %d", node["name"], len(rows))
    ctx = _topic_context(s, node["uid"])
    return ok({"topic": ctx, "n_results": len(rows), "related": rows, **_topic_note(ctx, "related topics", len(rows))})


@tool
def find_learning_resources(topic: str, level: str | None = None, resource_type: str | None = None,
                            limit: int = 10, namespace: str | None = None,
                            settings: Neo4jSettings | None = None) -> ToolResult:
    text = _text(topic, "topic")
    lvl = _optional_word(level, "level")
    rtype = _optional_word(resource_type, "resource_type")
    lim = _int(limit, "limit", 1, MAX_LIMIT)
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    node = _resolve(s, "Topic", text, ns)
    rows = _read(s, Q_RESOURCES, {"uid": node["uid"], "level": lvl, "rtype": rtype, "limit": lim})
    logger.info("resources topic=%r level=%s type=%s -> %d", node["name"], lvl, rtype, len(rows))
    ctx = _topic_context(s, node["uid"])
    return ok({"topic": ctx, "filters": {"level": lvl, "resource_type": rtype},
               "n_results": len(rows), "resources": rows, **_topic_note(ctx, "learning resources", len(rows)),
               "note": "Sample placeholder resources for demonstration."})


@tool
def find_topics_covered(name: str, limit: int = 100, namespace: str | None = None,
                        settings: Neo4jSettings | None = None) -> ToolResult:
    """Topics covered by a subject or a course (given by name or id)."""
    text = _text(name, "name")
    lim = _int(limit, "limit", 1, MAX_SCOPE_LIMIT)
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    node, kind = None, ""
    try:
        node, kind = _resolve(s, "Subject", text, ns), "Subject"
    except GraphError as sub_err:
        if sub_err.code != "subject_not_found":   # connection, config or empty-graph errors must surface
            raise
        try:
            node, kind = _resolve(s, "Course", text, ns), "Course"
        except GraphError as course_err:
            if course_err.code != "course_not_found":
                raise
            sugg = (sub_err.data or {}).get("suggestions", []) + (course_err.data or {}).get("suggestions", [])
            raise GraphError("scope_not_found", f"no subject or course named {text!r}"
                             + (f"; did you mean: {', '.join(sugg)}?" if sugg else ""),
                             {"query": text, "suggestions": sugg}) from None
    rows = _read(s, Q_SUBJECT_TOPICS if kind == "Subject" else Q_COURSE_TOPICS, {"uid": node["uid"], "limit": lim})
    out: dict[str, Any] = {"scope": {"type": kind, "id": node["id"], "name": node["name"]},
                           "n_results": len(rows), "topics": rows}
    if kind == "Course":
        out["subjects"] = [r["name"] for r in _read(s, Q_COURSE_SUBJECTS, {"uid": node["uid"]})]
    logger.info("covered %s=%r -> %d topics", kind, node["name"], len(rows))
    return ok(out)


Q_DIRECT_PREREQUISITES = """
MATCH (t:Topic {namespace: $ns}) WHERE t.id IN $ids
OPTIONAL MATCH (p:Topic {namespace: $ns})-[:PREREQUISITE_OF]->(t)
WITH t, p ORDER BY p.name
RETURN t.id AS id, t.name AS topic, collect(p.name) AS requires
"""


@tool
def find_direct_prerequisites(topic_ids: list[str], namespace: str | None = None,
                              settings: Neo4jSettings | None = None) -> ToolResult:
    """Direct prerequisites (distance 1) of several topics, given by id, in ONE query.
    Returns `edges` in the order of `topic_ids`: [{topic, requires: [names]}] for every topic that has at least one
    prerequisite; unknown ids are ignored. Used to add relationships to the topic list of a subject or course."""
    if not isinstance(topic_ids, list) or not all(isinstance(i, str) and i.strip() for i in topic_ids):
        raise GraphError("invalid_topic_ids", "topic_ids must be a list of non-empty strings")
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    rows = _read(s, Q_DIRECT_PREREQUISITES, {"ns": ns, "ids": topic_ids[:MAX_SCOPE_LIMIT]}) if topic_ids else []
    by_id = {r["id"]: r for r in rows}
    edges = [{"topic": by_id[i]["topic"], "requires": by_id[i]["requires"]}
             for i in topic_ids if i in by_id and by_id[i]["requires"]]
    return ok({"n_topics": len(rows), "edges": edges})


@tool
def search_graph(query: str, node_types: list[str] | None = None, limit: int = 10,
                 namespace: str | None = None, settings: Neo4jSettings | None = None) -> ToolResult:
    """Keyword search over node names and descriptions; every word must match (AND)."""
    text = _text(query, "query")
    tokens = re.findall(r"[a-z0-9]+", text.lower())[:8]
    if not tokens:
        raise GraphError("empty_query", "query contains no searchable words")
    lim = _int(limit, "limit", 1, MAX_LIMIT)
    if node_types is None:
        labels = list(NODE_LABELS)
    else:
        if not isinstance(node_types, (list, tuple)) or not node_types:
            raise GraphError("invalid_node_types", f"node_types must be a non-empty list from {NODE_LABELS}")
        by_lower = {n.lower(): n for n in NODE_LABELS}
        bad = [t for t in node_types if not isinstance(t, str) or t.lower() not in by_lower]
        if bad:
            raise GraphError("invalid_node_types", f"unknown node types {bad}; allowed: {NODE_LABELS}")
        labels = sorted({by_lower[t.lower()] for t in node_types})
    ns = _ns(namespace)
    s = settings or Neo4jSettings.from_config()
    rows = _read(s, Q_SEARCH, {"ns": ns, "labels": labels, "tokens": tokens, "limit": lim})
    if not rows and not _read(s, Q_NAMES, {"ns": ns, "label": "Topic"}):
        raise GraphError("graph_not_initialized", f"namespace '{ns}' is empty; run scripts/seed_graph.py")
    logger.info("search %r types=%s -> %d", text[:60], labels, len(rows))
    return ok({"query": text, "tokens": tokens, "node_types": labels, "n_results": len(rows), "results": rows})
