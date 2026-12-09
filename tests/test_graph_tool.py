"""Neo4j graph tool tests.

Database tests run against the project's Neo4j service but ONLY inside throwaway namespaces
named `test_<random>`: every node carries its namespace and every query filters on it, so the
project's own graph (namespace `edu_sample`) is never read or written. The cleanup helper
refuses to delete any namespace that does not start with `test_`. If Neo4j is not running, the
database tests are skipped with a clear reason; all validation tests still run.
"""
import ast
import re
import uuid
from pathlib import Path

import pytest

from src import config
from src.tools import graph_tool as g

BAD = g.Neo4jSettings("bolt://127.0.0.1:1", "neo4j", "irrelevant", "neo4j")    # nothing listens on port 1
GOOD = g.Neo4jSettings.from_config()
SEED = config.GRAPH_SEED_FILE
PROJECT_NS = config.GRAPH_NAMESPACE

EXPECTED_NODES = {"Course": 2, "Subject": 7, "Topic": 51, "Skill": 10, "LearningResource": 50}


def _neo4j_up() -> bool:
    try:
        return g.check_connection(GOOD)["status"] == "ok"
    except Exception:
        return False


NEO4J_UP = _neo4j_up()
needs_db = pytest.mark.skipif(not NEO4J_UP, reason="Neo4j is not running (docker compose up -d)")


def drop_test_namespace(ns: str) -> None:
    assert ns.startswith("test_"), "refusing to delete a non-test namespace"
    g._write(GOOD, g.Q_DELETE_NAMESPACE, {"ns": ns})


def counts(ns: str) -> dict:
    return g._counts(GOOD, ns)


@pytest.fixture(scope="module")
def ns():
    """One seeded throwaway namespace shared by the read-only query tests."""
    if not NEO4J_UP:
        pytest.skip("Neo4j is not running")
    name = f"test_{uuid.uuid4().hex[:10]}"
    before_project = counts(PROJECT_NS)
    r = g.initialize_graph(namespace=name)
    assert r["status"] == "ok", r
    yield name
    drop_test_namespace(name)
    assert counts(PROJECT_NS) == before_project, "the project graph must be untouched by the tests"


@pytest.fixture()
def fresh_ns():
    names: list[str] = []

    def make() -> str:
        names.append(f"test_{uuid.uuid4().hex[:10]}")
        return names[-1]

    yield make
    if NEO4J_UP:
        for n in names:
            drop_test_namespace(n)


def names(rows) -> list[str]:
    return [r["name"] for r in rows]


# ============================================================ configuration validation (no DB)
@pytest.mark.parametrize("uri,user,pw,db,fragment", [
    ("http://localhost:7687", "neo4j", "pw", "neo4j", "NEO4J_URI"),
    ("localhost:7687", "neo4j", "pw", "neo4j", "NEO4J_URI"),
    ("", "neo4j", "pw", "neo4j", "NEO4J_URI"),
    ("bolt://localhost:7687", "  ", "pw", "neo4j", "NEO4J_USER"),
    ("bolt://localhost:7687", "neo4j", "", "neo4j", "NEO4J_PASSWORD"),
    ("bolt://localhost:7687", "neo4j", "pw", "", "NEO4J_DATABASE"),
])
def test_invalid_connection_settings(uri, user, pw, db, fragment):
    r = g.check_connection(g.Neo4jSettings(uri, user, pw, db))
    assert r["status"] == "error" and r["data"] is None
    assert r["error"].startswith("invalid_config") and fragment in r["error"]


def test_password_is_never_shown_in_repr_or_errors():
    s = g.Neo4jSettings("bolt://127.0.0.1:1", "neo4j", "SuperSecret123", "neo4j")
    assert "SuperSecret123" not in repr(s)
    r = g.check_connection(s)
    assert r["status"] == "error" and "SuperSecret123" not in r["error"]


def test_settings_come_from_project_configuration():
    s = g.Neo4jSettings.from_config()
    assert (s.uri, s.user, s.database) == (config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_DATABASE)


def test_credentials_are_not_hardcoded_in_the_tool_source():
    src = Path(g.__file__).read_text(encoding="utf-8")
    assert "password=" not in src.replace("password=settings.password", "")  # no literal password arguments
    assert not re.search(r"auth=\(\s*['\"]", src)


# ============================================================ unavailable / wrong credentials
def test_unavailable_neo4j_is_a_structured_error():
    r = g.check_connection(BAD)
    assert r["status"] == "error" and r["data"] is None
    assert r["error"].startswith("neo4j_unavailable") and "docker compose up" in r["error"]


@pytest.mark.parametrize("call", [
    lambda: g.find_prerequisites("Perceptron", settings=BAD),
    lambda: g.find_dependent_topics("Perceptron", settings=BAD),
    lambda: g.find_related_topics("Perceptron", settings=BAD),
    lambda: g.find_learning_resources("Perceptron", settings=BAD),
    lambda: g.find_topics_covered("Statistics", settings=BAD),
    lambda: g.search_graph("regression", settings=BAD),
    lambda: g.get_graph_schema(settings=BAD),
    lambda: g.initialize_graph(settings=BAD),
])
def test_every_tool_reports_unavailable_database(call):
    r = call()
    assert r["status"] == "error" and r["error"].startswith("neo4j_unavailable")


@needs_db
def test_wrong_password_is_reported_as_auth_failure():
    r = g.check_connection(g.Neo4jSettings(config.NEO4J_URI, config.NEO4J_USER, "definitely-wrong", config.NEO4J_DATABASE))
    assert r["status"] == "error" and r["error"].startswith("neo4j_auth_failed")


@needs_db
def test_check_connection_ok():
    r = g.check_connection()
    assert r["status"] == "ok" and "Neo4j" in r["data"]["server"] and "password" not in str(r["data"]).lower()


# ============================================================ input validation (no DB needed)
@pytest.mark.parametrize("topic,code", [("", "empty_topic"), ("   \n", "empty_topic"), (None, "invalid_topic"),
                                        (42, "invalid_topic"), (["a"], "invalid_topic"), ("x" * 201, "invalid_topic")])
@pytest.mark.parametrize("fn", [g.find_prerequisites, g.find_dependent_topics, g.find_related_topics,
                                g.find_learning_resources])
def test_invalid_topic_inputs(fn, topic, code):
    r = fn(topic, settings=BAD)                       # validation happens before any connection
    assert r["status"] == "error" and r["error"].startswith(code)


@pytest.mark.parametrize("depth", [0, -1, 7, 100, "2", 2.5, None, True])
@pytest.mark.parametrize("fn", [g.find_prerequisites, g.find_dependent_topics])
def test_invalid_traversal_depth(fn, depth):
    r = fn("Perceptron", max_depth=depth, settings=BAD)
    assert r["status"] == "error" and r["error"].startswith("invalid_max_depth")


@pytest.mark.parametrize("limit", [0, -3, 51, "5", 1.5, None, True])
def test_invalid_limits(limit):
    for r in (g.find_related_topics("Perceptron", limit=limit, settings=BAD),
              g.find_learning_resources("Perceptron", limit=limit, settings=BAD),
              g.search_graph("regression", limit=limit, settings=BAD)):
        assert r["status"] == "error" and r["error"].startswith("invalid_limit")
    assert g.find_topics_covered("Statistics", limit=201, settings=BAD)["error"].startswith("invalid_limit")


@pytest.mark.parametrize("bad_ns", ["", "has space", "semi;colon", "a" * 41, "ünï", "x'y", 5])
def test_invalid_namespace(bad_ns):
    assert g.find_prerequisites("Perceptron", namespace=bad_ns, settings=BAD)["error"].startswith("invalid_namespace")
    assert g.initialize_graph(namespace=bad_ns, settings=BAD)["error"].startswith("invalid_namespace")


@pytest.mark.parametrize("kw,code", [({"level": 5}, "invalid_level"), ({"level": "be;gin"}, "invalid_level"),
                                     ({"resource_type": ["x"]}, "invalid_resource_type")])
def test_invalid_resource_filters(kw, code):
    assert g.find_learning_resources("Perceptron", settings=BAD, **kw)["error"].startswith(code)


@pytest.mark.parametrize("q,code", [("", "empty_query"), ("   ", "empty_query"), ("!!! ???", "empty_query"),
                                    (None, "invalid_query"), (7, "invalid_query")])
def test_invalid_search_queries(q, code):
    assert g.search_graph(q, settings=BAD)["error"].startswith(code)


@pytest.mark.parametrize("types", [[], "Topic", ["Planet"], ["Topic", 3], 5])
def test_invalid_node_types(types):
    assert g.search_graph("regression", node_types=types, settings=BAD)["error"].startswith("invalid_node_types")


def test_include_same_subject_must_be_boolean():
    assert g.find_related_topics("Perceptron", include_same_subject="yes", settings=BAD)["error"].startswith(
        "invalid_include_same_subject")


def test_missing_and_empty_seed_files(tmp_path):
    r = g.initialize_graph(seed_file=tmp_path / "nope.cypher", settings=BAD)
    assert r["error"].startswith("seed_file_not_found")
    empty = tmp_path / "empty.cypher"
    empty.write_text("// only a comment\n", encoding="utf-8")
    assert g.initialize_graph(seed_file=empty, settings=BAD)["error"].startswith("seed_file_empty")


# ============================================================ safe, parameterized Cypher (static)
def test_seed_script_is_idempotent_by_construction():
    stmts = g._split_statements(SEED.read_text(encoding="utf-8"))
    data = [s for s in stmts if not s.upper().startswith(("CREATE CONSTRAINT", "CREATE INDEX"))]
    assert len(stmts) > 8 and data
    for s in stmts:
        assert not re.search(r"\b(DELETE|DROP|REMOVE|DETACH|CALL)\b", s, re.I), s[:80]
    for s in data:
        assert "$ns" in s and "MERGE" in s
        assert not re.search(r"\bCREATE\b\s*\(", s, re.I), "data must use MERGE, not CREATE"
    for s in stmts:
        if s.upper().startswith("CREATE"):
            assert "IF NOT EXISTS" in s


def test_seed_script_labels_the_data_as_sample_content():
    text = SEED.read_text(encoding="utf-8")
    assert "DEMONSTRATION CONTENT" in text and "NOT an" in text and "authoritative" in text
    assert text.count("sample = true") >= 5


def test_no_cypher_is_built_from_strings_in_the_tool_source():
    """Queries must be constants: no f-strings, concatenation, .format or % formatting of Cypher."""
    cypher = re.compile(r"\b(MATCH|RETURN|MERGE|DETACH|UNWIND|CALL)\b")
    tree = ast.parse(Path(g.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(p.value for p in node.values if isinstance(p, ast.Constant))
            assert not cypher.search(text), f"f-string builds Cypher: {text[:60]}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            for side in (node.left, node.right):
                if isinstance(side, ast.Constant) and isinstance(side.value, str):
                    assert not cypher.search(side.value), f"string operation on Cypher: {side.value[:60]}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                assert not cypher.search(node.func.value.value)


def test_every_query_constant_uses_parameters_for_user_values():
    consts = {k: v for k, v in vars(g).items() if k.startswith("Q_") and isinstance(v, str)}
    assert len(consts) >= 15
    for name, q in consts.items():
        assert not re.search(r"\{\s*\}|%s|%\(", q), name                       # no format placeholders
        assert not re.search(r"'[^']*\$[a-z_]+[^']*'", q) or name == "Q_RESOLVE", name   # no $param inside a literal
    # variable-length patterns are bounded by a constant, never by input
    for name in ("Q_PREREQUISITES", "Q_DEPENDENTS"):
        assert "*1..6" in consts[name] and "$max_depth" in consts[name]
    assert g.MAX_DEPTH == 6


# ============================================================ initialization and idempotent seeding
@needs_db
def test_graph_initialization_creates_the_expected_graph(ns):
    c = counts(ns)
    assert c["nodes"] == EXPECTED_NODES and c["total_nodes"] == 120
    assert c["relationships"] == {"HAS_SUBJECT": 7, "CONTAINS_TOPIC": 51, "PREREQUISITE_OF": 67,
                                  "RELATED_TO": 11, "TEACHES": 53, "RECOMMENDS": 58}
    assert c["total_relationships"] == 247


@needs_db
def test_graph_matches_the_seed_script_exactly(ns):
    """Every edge listed in the script exists: catches typos that MATCH would silently skip."""
    stmts = g._split_statements(SEED.read_text(encoding="utf-8"))
    pair = re.compile(r"\[\s*'([^']+)'\s*,\s*'([^']+)'\s*\]")
    c = counts(ns)["relationships"]
    for rel in ("HAS_SUBJECT", "PREREQUISITE_OF", "RELATED_TO", "TEACHES"):
        stmt = next(s for s in stmts if f"MERGE (" in s and f"-[:{rel}]->" in s and "AS e" in s)
        pairs = pair.findall(stmt.split("AS e")[0])
        assert len(pairs) == len(set(pairs)) == c[rel], rel
    res = next(s for s in stmts if "LearningResource" in s and "UNWIND [" in s)
    n_rec = sum(len(re.findall(r"'[^']+'", t)) for t in re.findall(r"topics:\[([^\]]*)\]", res))
    assert n_rec == c["RECOMMENDS"]


@needs_db
def test_seeded_graph_integrity(ns):
    r = g.initialize_graph(namespace=ns)["data"]
    assert r["integrity"] == {"prerequisite_cycles": 0, "topics_without_subject": 0}
    assert g._read(GOOD, "MATCH (n {namespace: $ns}) WHERE n.sample IS NULL OR n.uid IS NULL RETURN count(n) AS c", {"ns": ns})[0]["c"] == 0
    assert g._read(GOOD, "MATCH (n:Topic {namespace: $ns}) WHERE NOT n.difficulty IN [1,2,3,4,5] RETURN count(n) AS c", {"ns": ns})[0]["c"] == 0


@needs_db
def test_repeated_seeding_creates_no_duplicates(ns):
    before = counts(ns)
    r = g.initialize_graph(namespace=ns)
    assert r["status"] == "ok"
    assert r["data"]["created_nodes"] == 0 and r["data"]["created_relationships"] == 0
    assert counts(ns) == before
    dup = g._read(GOOD, "MATCH (n {namespace: $ns}) WITH n.uid AS u, count(*) AS c WHERE c > 1 RETURN count(*) AS d", {"ns": ns})
    assert dup[0]["d"] == 0
    parallel = g._read(GOOD, "MATCH (a {namespace: $ns})-[r]->(b) WITH a, b, type(r) AS t, count(*) AS c WHERE c > 1 RETURN count(*) AS d", {"ns": ns})
    assert parallel[0]["d"] == 0


@needs_db
def test_constraints_exist():
    rows = g._read(GOOD, "SHOW CONSTRAINTS YIELD name WHERE name ENDS WITH '_uid' RETURN name", {})
    assert {r["name"] for r in rows} >= {"course_uid", "subject_uid", "topic_uid", "skill_uid", "resource_uid"}


@needs_db
def test_reset_only_affects_its_own_namespace(fresh_ns):
    a, other = fresh_ns(), fresh_ns()
    assert g.initialize_graph(namespace=a)["status"] == "ok"
    assert g.initialize_graph(namespace=other)["status"] == "ok"
    g._write(GOOD, "MATCH (t:Topic {uid: $u}) SET t.marker = 'keep'", {"u": f"{other}|topic-python-basics"})
    r = g.initialize_graph(namespace=a, reset=True)
    assert r["status"] == "ok" and r["data"]["counts_before"]["total_nodes"] == 0       # emptied, then re-seeded
    assert r["data"]["created_nodes"] == 120
    assert counts(other)["total_nodes"] == 120
    assert g._read(GOOD, "MATCH (t:Topic {uid: $u}) RETURN t.marker AS m", {"u": f"{other}|topic-python-basics"})[0]["m"] == "keep"


@needs_db
def test_failed_seed_rolls_back_completely(fresh_ns, tmp_path):
    name = fresh_ns()
    bad = tmp_path / "bad.cypher"
    bad.write_text("MERGE (n:Topic {uid: $ns + '|topic-a'}) SET n.namespace = $ns, n.id = 'topic-a', n.name = 'A';\n"
                   "THIS IS NOT CYPHER;", encoding="utf-8")
    r = g.initialize_graph(namespace=name, seed_file=bad)
    assert r["status"] == "error" and r["error"].startswith("neo4j_error")
    assert counts(name)["total_nodes"] == 0                                               # all or nothing


# ============================================================ schema
@needs_db
def test_graph_schema_describes_types_directions_and_counts(ns):
    r = g.get_graph_schema(namespace=ns)
    assert r["status"] == "ok"
    d = r["data"]
    assert set(d["node_types"]) == set(EXPECTED_NODES) and d["node_types"]["Topic"]["count"] == 51
    pre = d["relationships"]["PREREQUISITE_OF"]
    assert (pre["from"], pre["to"], pre["count"]) == ("Topic", "Topic", 67) and "learn A before B" in pre["meaning"]
    assert (d["relationships"]["HAS_SUBJECT"]["from"], d["relationships"]["HAS_SUBJECT"]["to"]) == ("Course", "Subject")
    assert set(d["relationships"]) == {"HAS_SUBJECT", "CONTAINS_TOPIC", "PREREQUISITE_OF", "RELATED_TO", "TEACHES", "RECOMMENDS"}
    assert d["total_nodes"] == 120 and "demonstration" in d["note"].lower()


@needs_db
def test_empty_or_unknown_namespace_is_reported(fresh_ns):
    empty = fresh_ns()
    for r in (g.get_graph_schema(namespace=empty), g.find_prerequisites("Perceptron", namespace=empty),
              g.find_dependent_topics("Perceptron", namespace=empty), g.find_related_topics("Perceptron", namespace=empty),
              g.find_learning_resources("Perceptron", namespace=empty), g.find_topics_covered("Statistics", namespace=empty),
              g.search_graph("regression", namespace=empty)):
        assert r["status"] == "error" and r["error"].startswith("graph_not_initialized"), r


# ============================================================ prerequisites
@needs_db
def test_direct_prerequisites(ns):
    r = g.find_prerequisites("Machine Learning Concepts", max_depth=1, namespace=ns)
    assert r["status"] == "ok" and r["error"] is None
    d = r["data"]
    assert set(names(d["prerequisites"])) == {"Pandas DataFrames", "Descriptive Statistics"}
    assert all(p["distance"] == 1 and p["direct"] for p in d["prerequisites"])
    assert d["topic"]["name"] == "Machine Learning Concepts" and d["topic"]["subject"] == "Machine Learning"
    assert "Predictive" in " ".join(d["topic"]["skills"]) and d["max_depth"] == 1


@needs_db
def test_transitive_prerequisites_depth_limit_and_ordering(ns):
    d3 = g.find_prerequisites("Machine Learning Concepts", max_depth=3, namespace=ns)["data"]
    d6 = g.find_prerequisites("Machine Learning Concepts", max_depth=6, namespace=ns)["data"]
    n3, n6 = set(names(d3["prerequisites"])), set(names(d6["prerequisites"]))
    assert "NumPy Arrays" in n3 and "Python Basics" not in n3          # Python Basics is 4 steps away
    assert "Python Basics" in n6 and n3 < n6
    assert d3["n_results"] == len(d3["prerequisites"]) == len(n3)
    dist = [p["distance"] for p in d6["prerequisites"]]
    assert dist == sorted(dist, reverse=True)                          # most foundational first
    basics = next(p for p in d6["prerequisites"] if p["name"] == "Python Basics")
    assert basics["distance"] == 4 and basics["path"][0] == "Python Basics" and basics["path"][-1] == "Machine Learning Concepts"
    assert len(basics["path"]) == 5


@needs_db
def test_default_depth_is_three(ns):
    r = g.find_prerequisites("Machine Learning Concepts", namespace=ns)["data"]
    assert r["max_depth"] == 3 and max(p["distance"] for p in r["prerequisites"]) <= 3


@needs_db
@pytest.mark.parametrize("ref", ["Machine Learning Concepts", "machine learning concepts", "  Machine   Learning  Concepts ",
                                 "topic-ml-concepts", "ml-concepts", "ML-CONCEPTS"])
def test_topic_can_be_given_by_name_or_id(ns, ref):
    r = g.find_prerequisites(ref, max_depth=1, namespace=ns)
    assert r["status"] == "ok" and r["data"]["topic"]["name"] == "Machine Learning Concepts"


@needs_db
def test_topic_without_prerequisites_returns_empty_list(ns):
    r = g.find_prerequisites("Python Basics", namespace=ns)
    assert r["status"] == "ok" and r["data"]["prerequisites"] == [] and r["data"]["n_results"] == 0


@needs_db
def test_unknown_topic_is_a_structured_error_with_suggestions(ns):
    r = g.find_prerequisites("Quantum Basket Weaving", namespace=ns)
    assert r["status"] == "error" and r["error"].startswith("topic_not_found")
    assert r["data"]["query"] == "Quantum Basket Weaving" and r["data"]["suggestions"] == []
    near = g.find_prerequisites("Machine Learning Concept", namespace=ns)
    assert near["error"].startswith("topic_not_found") and "Machine Learning Concepts" in near["data"]["suggestions"]
    assert "did you mean" in near["error"]
    partial = g.find_prerequisites("joins", namespace=ns)                 # never guessed silently
    assert partial["error"].startswith("topic_not_found") and "SQL Joins" in partial["data"]["suggestions"]


@needs_db
def test_cross_subject_prerequisites_are_found(ns):
    r = g.find_prerequisites("Multilayer Perceptrons", max_depth=6, namespace=ns)["data"]["prerequisites"]
    subjects = {p["subject"] for p in r}
    assert {"Machine Learning", "Linear Algebra", "Neural Networks"} <= subjects


# ============================================================ dependents
@needs_db
def test_dependent_topics(ns):
    r = g.find_dependent_topics("Perceptron", max_depth=1, namespace=ns)
    assert r["status"] == "ok" and names(r["data"]["dependents"]) == ["Multilayer Perceptrons"]
    deep = g.find_dependent_topics("Python Basics", max_depth=2, namespace=ns)["data"]["dependents"]
    assert {"Control Flow", "Python Data Structures"} <= {p["name"] for p in deep if p["distance"] == 1}
    assert "Functions and Modules" in {p["name"] for p in deep if p["distance"] == 2}
    d = [p["distance"] for p in deep]
    assert d == sorted(d) and all(p["distance"] <= 2 for p in deep)       # nearest first, depth respected


@needs_db
def test_topic_without_dependents(ns):
    r = g.find_dependent_topics("Attention and Transformers", namespace=ns)
    assert r["status"] == "ok" and r["data"]["dependents"] == []


@needs_db
def test_prerequisites_and_dependents_are_exact_inverses(ns):
    """B is a (transitive) prerequisite of A  <=>  A is a dependent of B, for every topic."""
    topics = [r["name"] for r in g.search_graph("a", node_types=["Topic"], limit=50, namespace=ns)["data"]["results"]]
    all_topics = g._read(GOOD, "MATCH (t:Topic {namespace: $ns}) RETURN t.name AS name", {"ns": ns})
    assert len(topics) <= len(all_topics) == 51
    pre, dep = set(), set()
    for t in (r["name"] for r in all_topics):
        for p in g.find_prerequisites(t, max_depth=6, namespace=ns)["data"]["prerequisites"]:
            pre.add((p["name"], t))
        for d in g.find_dependent_topics(t, max_depth=6, namespace=ns)["data"]["dependents"]:
            dep.add((t, d["name"]))
    assert pre == dep and len(pre) > 100


# ============================================================ related topics
@needs_db
def test_related_topics_are_undirected(ns):
    a = g.find_related_topics("Statistical Regression", namespace=ns)["data"]["related"]
    b = g.find_related_topics("Linear Regression for Prediction", namespace=ns)["data"]["related"]
    assert "Linear Regression for Prediction" in names(a) and "Statistical Regression" in names(b)
    assert all(r["relationship"] == "RELATED_TO" for r in a + b)
    assert all({"id", "name", "difficulty", "subject", "description"} <= set(r) for r in a)


@needs_db
def test_related_topics_optionally_include_same_subject(ns):
    plain = g.find_related_topics("Perceptron", namespace=ns)["data"]
    assert plain["related"] == []
    sib = g.find_related_topics("Perceptron", include_same_subject=True, namespace=ns)["data"]["related"]
    assert sib and all(r["relationship"] == "SAME_SUBJECT" and r["subject"] == "Neural Networks" for r in sib)
    assert "Perceptron" not in names(sib)
    limited = g.find_related_topics("Perceptron", include_same_subject=True, limit=2, namespace=ns)["data"]["related"]
    assert len(limited) == 2


@needs_db
def test_related_topics_unknown_topic(ns):
    assert g.find_related_topics("Nope Nope", namespace=ns)["error"].startswith("topic_not_found")


# ============================================================ learning resources
@needs_db
def test_learning_resources_ranked_with_context(ns):
    r = g.find_learning_resources("Pandas DataFrames", namespace=ns)
    assert r["status"] == "ok"
    d = r["data"]
    res = d["resources"]
    assert [x["rank"] for x in res] == sorted(x["rank"] for x in res) and res[0]["rank"] == 1
    assert res[0]["name"].startswith("Sample Tutorial") and {"type", "level", "estimated_hours"} <= set(res[0])
    assert any(x["type"] == "project" and x["rank"] == 2 for x in res)
    assert d["topic"]["subject"] == "Python Programming" and "Data Wrangling and Cleaning" in d["topic"]["skills"]
    assert "placeholder" in d["note"].lower()


@needs_db
def test_learning_resource_filters_and_limit(ns):
    inter = g.find_learning_resources("Pandas DataFrames", level="Intermediate", namespace=ns)["data"]
    assert inter["n_results"] == 2 and all(x["level"] == "intermediate" for x in inter["resources"])
    proj = g.find_learning_resources("Pandas DataFrames", resource_type="project", namespace=ns)["data"]["resources"]
    assert len(proj) == 1 and proj[0]["type"] == "project"
    assert g.find_learning_resources("Pandas DataFrames", level="beginner", namespace=ns)["data"]["resources"] == []
    assert len(g.find_learning_resources("Pandas DataFrames", limit=1, namespace=ns)["data"]["resources"]) == 1


@needs_db
def test_shared_resource_is_recommended_by_several_topics(ns):
    a = g.find_learning_resources("Model Evaluation", namespace=ns)["data"]["resources"]
    b = g.find_learning_resources("Regularization and Overfitting", namespace=ns)["data"]["resources"]
    assert set(names(a)) & set(names(b))                                  # one reading covers both topics


@needs_db
def test_learning_resources_unknown_topic(ns):
    assert g.find_learning_resources("Underwater Basket Science", namespace=ns)["error"].startswith("topic_not_found")


# ============================================================ subject / course coverage
@needs_db
def test_topics_covered_by_subject(ns):
    r = g.find_topics_covered("Linear Algebra", namespace=ns)
    assert r["status"] == "ok"
    d = r["data"]
    assert d["scope"] == {"type": "Subject", "id": "subject-linear-algebra", "name": "Linear Algebra"}
    assert d["n_results"] == 6 and names(d["topics"])[0] == "Vectors"
    diff = [t["difficulty"] for t in d["topics"]]
    assert diff == sorted(diff) and all(t["subject"] == "Linear Algebra" for t in d["topics"])


@needs_db
def test_topics_covered_by_course_and_by_id(ns):
    d = g.find_topics_covered("Applied Machine Learning (Sample)", namespace=ns)["data"]
    assert d["scope"]["type"] == "Course" and d["n_results"] == 9 + 7 + 7
    assert d["subjects"] == ["Data Engineering", "Machine Learning", "Neural Networks"]
    assert {t["subject"] for t in d["topics"]} == set(d["subjects"])
    by_id = g.find_topics_covered("subject-statistics", namespace=ns)["data"]
    assert by_id["scope"]["name"] == "Statistics" and by_id["n_results"] == 7
    assert g.find_topics_covered("data science foundations (sample)", namespace=ns)["data"]["n_results"] == 8 + 7 + 7 + 6


@needs_db
def test_topics_covered_limit_and_unknown_scope(ns):
    assert len(g.find_topics_covered("Statistics", limit=3, namespace=ns)["data"]["topics"]) == 3
    r = g.find_topics_covered("Astrology", namespace=ns)
    assert r["status"] == "error" and r["error"].startswith("scope_not_found")
    near = g.find_topics_covered("Statistic", namespace=ns)
    assert near["error"].startswith("scope_not_found") and "Statistics" in near["data"]["suggestions"]


# ============================================================ keyword search
@needs_db
def test_search_graph_across_node_types(ns):
    r = g.search_graph("regression", namespace=ns)
    assert r["status"] == "ok"
    res = r["data"]["results"]
    found = names(res)
    assert {"Statistical Regression", "Linear Regression for Prediction", "Logistic Regression"} <= set(found)
    assert {"Topic", "LearningResource"} <= {x["label"] for x in res}
    assert all({"label", "id", "name", "description"} <= set(x) for x in res)
    assert r["data"]["tokens"] == ["regression"]


@needs_db
def test_search_graph_filters_by_node_type_and_requires_all_words(ns):
    skills = g.search_graph("model", node_types=["skill"], namespace=ns)["data"]["results"]
    assert skills and all(x["label"] == "Skill" for x in skills)
    top = g.search_graph("sql joins", namespace=ns)["data"]["results"]
    assert top[0]["name"] == "SQL Joins"
    assert g.search_graph("sql zzzunmatched", namespace=ns)["data"]["results"] == []
    assert len(g.search_graph("sample", limit=4, namespace=ns)["data"]["results"]) == 4


@needs_db
def test_search_graph_no_match_is_an_empty_ok_result(ns):
    r = g.search_graph("xyzzy plugh", namespace=ns)
    assert r["status"] == "ok" and r["data"]["n_results"] == 0


# ============================================================ injection safety (live)
INJECTIONS = ["x' OR 1=1 //", "'; MATCH (n) DETACH DELETE n; //", "Python Basics' RETURN 1 //",
              "\" }) MATCH (n) DETACH DELETE n //", "topic-python-basics' OR ''='", "$ns", "{namespace: 'edu_sample'}"]


@needs_db
@pytest.mark.parametrize("payload", INJECTIONS)
def test_injection_attempts_are_treated_as_plain_text(ns, payload):
    before, project_before = counts(ns), counts(PROJECT_NS)
    for r in (g.find_prerequisites(payload, namespace=ns), g.find_dependent_topics(payload, namespace=ns),
              g.find_related_topics(payload, namespace=ns), g.find_learning_resources(payload, namespace=ns),
              g.find_topics_covered(payload, namespace=ns)):
        assert r["status"] == "error" and r["error"].split(":")[0] in ("topic_not_found", "scope_not_found")
    for r in (g.search_graph(payload, namespace=ns),):
        assert r["status"] in ("ok", "error")
    assert counts(ns) == before and counts(PROJECT_NS) == project_before        # nothing deleted or changed


@needs_db
def test_resource_filter_injection_is_inert(ns):
    r = g.find_learning_resources("Pandas DataFrames", level="beginner' OR 1=1 //", namespace=ns)
    assert r["status"] == "error" and r["error"].startswith("invalid_level")
    assert counts(ns)["total_nodes"] == 120


@needs_db
def test_queries_never_leak_across_namespaces(ns, fresh_ns):
    other = fresh_ns()
    assert g.find_prerequisites("Perceptron", namespace=other)["error"].startswith("graph_not_initialized")
    g.initialize_graph(namespace=other)
    # same topic names exist in both namespaces, but each query only sees its own
    a = g.find_learning_resources("Pandas DataFrames", namespace=ns)["data"]["resources"]
    b = g.find_learning_resources("Pandas DataFrames", namespace=other)["data"]["resources"]
    assert names(a) == names(b) and len(a) == 2                               # no doubled results


# ============================================================ envelope contract
@needs_db
def test_all_results_use_the_standard_envelope(ns):
    ok_results = [g.find_prerequisites("Perceptron", namespace=ns), g.find_dependent_topics("Perceptron", namespace=ns),
                  g.find_related_topics("Perceptron", namespace=ns), g.find_learning_resources("Perceptron", namespace=ns),
                  g.find_topics_covered("Statistics", namespace=ns), g.search_graph("python", namespace=ns),
                  g.get_graph_schema(namespace=ns)]
    for r in ok_results:
        assert set(r) == {"status", "data", "error"} and r["status"] == "ok" and r["error"] is None and r["data"]
    bad_results = [g.find_prerequisites("zzz", namespace=ns), g.find_prerequisites("", namespace=ns),
                   g.search_graph("", namespace=ns)]
    for r in bad_results:
        assert set(r) == {"status", "data", "error"} and r["status"] == "error"
        assert isinstance(r["error"], str) and re.match(r"^[a-z_]+: ", r["error"])


# ============================================================ one-query prerequisite edges (REAL Neo4j)
@needs_db
def test_direct_prerequisites_for_many_topics_use_exactly_one_query(ns, monkeypatch):
    topics = g.find_topics_covered("Python Programming", namespace=ns)["data"]["topics"]
    ids = [t["id"] for t in topics]
    seen: list[str] = []
    real_read = g._read
    monkeypatch.setattr(g, "_read", lambda s, q, p: (seen.append(q), real_read(s, q, p))[1])
    r = g.find_direct_prerequisites(ids, namespace=ns)
    assert r["status"] == "ok" and len(seen) == 1                    # no N+1: one Cypher round trip for every topic
    edges = {e["topic"]: e["requires"] for e in r["data"]["edges"]}
    assert edges["Pandas DataFrames"] == ["NumPy Arrays"] and edges["Control Flow"] == ["Python Basics"]
    assert "Python Basics" not in edges                              # a root topic has no prerequisite edge
    assert edges["Functions and Modules"] == ["Control Flow", "Python Data Structures"]      # sorted by name


@needs_db
def test_direct_prerequisites_match_the_per_topic_traversal(ns):
    """The one-query result equals what find_prerequisites(depth 1) reports for each topic (same relationships)."""
    topics = g.find_topics_covered("Python Programming", namespace=ns)["data"]["topics"]
    batch = {e["topic"]: e["requires"]
             for e in g.find_direct_prerequisites([t["id"] for t in topics], namespace=ns)["data"]["edges"]}
    for t in topics:
        single = [p["name"] for p in g.find_prerequisites(t["name"], max_depth=1, namespace=ns)["data"]["prerequisites"]]
        assert sorted(single) == batch.get(t["name"], [])


def test_direct_prerequisites_validate_input_and_report_an_unavailable_database():
    assert g.find_direct_prerequisites("not a list")["error"].startswith("invalid_topic_ids")
    assert g.find_direct_prerequisites([""])["error"].startswith("invalid_topic_ids")
    assert g.find_direct_prerequisites(["a"], settings=BAD)["error"].startswith("neo4j_unavailable")
    assert g.find_direct_prerequisites([], settings=GOOD, namespace="no_such_ns")["status"] == "ok"      # nothing to look up


# ============================================================ "the topic exists" is stated explicitly (REAL Neo4j unless noted)
@needs_db
def test_a_topic_without_prerequisites_is_reported_as_found(ns):
    r = g.find_prerequisites("Python Basics", namespace=ns)
    d = r["data"]
    assert r["status"] == "ok" and d["topic"]["name"] == "Python Basics" and d["n_results"] == 0 and d["prerequisites"] == []
    assert d["topic_found"] is True
    assert d["topic_note"] == "The topic 'Python Basics' exists in the graph. No prerequisite relationships were returned within depth 3."


@needs_db
def test_a_topic_with_prerequisites_is_reported_as_found_with_their_count(ns):
    d = g.find_prerequisites("Machine Learning Concepts", namespace=ns)["data"]
    assert d["topic_found"] is True and d["n_results"] == len(d["prerequisites"]) > 0
    assert d["topic_note"] == f"The topic 'Machine Learning Concepts' exists in the graph; {d['n_results']} prerequisite relationships returned within depth 3."


@needs_db
@pytest.mark.parametrize("call, key, what", [
    (lambda ns: g.find_dependent_topics("Python Basics", namespace=ns), "dependents", "dependent topics"),
    (lambda ns: g.find_related_topics("Statistical Regression", namespace=ns), "related", "related topics"),
    (lambda ns: g.find_learning_resources("Pandas DataFrames", namespace=ns), "resources", "learning resources"),
])
def test_the_other_topic_queries_state_that_the_topic_exists_and_keep_their_results(ns, call, key, what):
    d = call(ns)["data"]
    assert d["topic_found"] is True and d["topic"]["name"] and what in d["topic_note"] and d["n_results"] == len(d[key]) > 0


@needs_db
def test_the_topic_notes_say_none_were_returned_when_a_list_is_empty(ns):
    d = g.find_dependent_topics("Python Basics", max_depth=1, namespace=ns)["data"]
    assert d["topic_found"] is True and "exists in the graph" in d["topic_note"]
    leaf = g.find_dependent_topics("Attention and Transformers", namespace=ns)["data"]           # nothing depends on it
    assert leaf["n_results"] == 0 and leaf["topic_found"] is True and "No dependent topics were returned within depth 3" in leaf["topic_note"]


@needs_db
def test_a_topic_that_does_not_exist_is_an_error_without_a_found_flag(ns):
    r = g.find_prerequisites("Python Basicz", namespace=ns)
    assert r["status"] == "error" and r["error"].startswith("topic_not_found")
    assert "Python Basics" in r["data"]["suggestions"] and "topic_found" not in (r["data"] or {})


def test_an_unreachable_database_is_neo4j_unavailable_for_the_topic_queries():
    for fn in (g.find_prerequisites, g.find_dependent_topics, g.find_related_topics, g.find_learning_resources):
        r = fn("Python Basics", settings=BAD)
        assert r["status"] == "error" and r["error"].startswith("neo4j_unavailable") and "topic_found" not in (r["data"] or {})
