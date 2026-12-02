// =====================================================================================
// SAMPLE EDUCATIONAL KNOWLEDGE GRAPH - DEMONSTRATION CONTENT ONLY
// Written for a university project to demonstrate graph queries. It is NOT an
// authoritative academic curriculum; topics, prerequisites, difficulty levels and
// learning resources are illustrative. Resource titles are placeholders, not real
// publications, and carry no URLs.
//
// Schema (directions matter):
//   (Course)-[:HAS_SUBJECT]->(Subject)-[:CONTAINS_TOPIC]->(Topic)
//   (Topic)-[:PREREQUISITE_OF]->(Topic)      A -> B  means "learn A before B"
//   (Topic)-[:RELATED_TO]->(Topic)           stored once; queried as undirected
//   (Topic)-[:TEACHES]->(Skill)
//   (Topic)-[:RECOMMENDS {rank}]->(LearningResource)      rank 1 = primary resource
//
// Every node has: uid (unique, "<namespace>|<id>"), id, namespace, name, name_key
// (lower-case name for lookups), description, sample = true.
// Statements are separated by semicolons and use the parameter $ns (the namespace),
// so the script is idempotent: it only uses MERGE, and can be run any number of times.
// Run with scripts/seed_graph.py, or paste into cypher-shell after ":param ns => 'edu_sample'".
// =====================================================================================

// ---- constraints and indexes (idempotent) ----
CREATE CONSTRAINT course_uid IF NOT EXISTS FOR (n:Course) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT subject_uid IF NOT EXISTS FOR (n:Subject) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT topic_uid IF NOT EXISTS FOR (n:Topic) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT skill_uid IF NOT EXISTS FOR (n:Skill) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT resource_uid IF NOT EXISTS FOR (n:LearningResource) REQUIRE n.uid IS UNIQUE;
CREATE INDEX topic_name_key IF NOT EXISTS FOR (n:Topic) ON (n.name_key);

// ---- courses ----
UNWIND [
  {id:'data-science-foundations', name:'Data Science Foundations (Sample)', level:'introductory', description:'Sample course covering programming, databases, statistics and linear algebra.'},
  {id:'applied-machine-learning', name:'Applied Machine Learning (Sample)', level:'intermediate', description:'Sample course covering machine learning, neural networks and data engineering.'}
] AS row
MERGE (n:Course {uid: $ns + '|course-' + row.id})
SET n.id = 'course-' + row.id, n.namespace = $ns, n.name = row.name, n.name_key = toLower(row.name),
    n.level = row.level, n.description = row.description, n.sample = true;

// ---- subjects ----
UNWIND [
  {id:'python-programming', name:'Python Programming', description:'Programming fundamentals and the Python data libraries.'},
  {id:'sql-databases', name:'SQL and Databases', description:'Relational databases, SQL queries and database design.'},
  {id:'statistics', name:'Statistics', description:'Descriptive statistics, probability and statistical inference.'},
  {id:'linear-algebra', name:'Linear Algebra', description:'Vectors, matrices and matrix decompositions.'},
  {id:'machine-learning', name:'Machine Learning', description:'Classical supervised and unsupervised learning methods.'},
  {id:'neural-networks', name:'Neural Networks', description:'Deep learning models and how they are trained.'},
  {id:'data-engineering', name:'Data Engineering', description:'Moving, storing and preparing data at scale.'}
] AS row
MERGE (n:Subject {uid: $ns + '|subject-' + row.id})
SET n.id = 'subject-' + row.id, n.namespace = $ns, n.name = row.name, n.name_key = toLower(row.name),
    n.description = row.description, n.sample = true;

// ---- course HAS_SUBJECT subject ----
UNWIND [
  ['data-science-foundations','python-programming'], ['data-science-foundations','sql-databases'],
  ['data-science-foundations','statistics'], ['data-science-foundations','linear-algebra'],
  ['applied-machine-learning','machine-learning'], ['applied-machine-learning','neural-networks'],
  ['applied-machine-learning','data-engineering']
] AS e
MATCH (c:Course {uid: $ns + '|course-' + e[0]}), (s:Subject {uid: $ns + '|subject-' + e[1]})
MERGE (c)-[:HAS_SUBJECT]->(s);

// ---- topics, each contained in exactly one subject ----
UNWIND [
  {id:'python-basics', subject:'python-programming', difficulty:1, name:'Python Basics', description:'Variables, numeric and text types, operators, and basic input and output.'},
  {id:'control-flow', subject:'python-programming', difficulty:1, name:'Control Flow', description:'Conditionals and loops for directing program execution.'},
  {id:'functions-modules', subject:'python-programming', difficulty:2, name:'Functions and Modules', description:'Defining functions, parameters and return values, and organizing code into modules.'},
  {id:'data-structures', subject:'python-programming', difficulty:2, name:'Python Data Structures', description:'Lists, tuples, dictionaries and sets, and when to use each.'},
  {id:'file-handling-errors', subject:'python-programming', difficulty:2, name:'File Handling and Errors', description:'Reading and writing files and handling exceptions.'},
  {id:'python-oop', subject:'python-programming', difficulty:3, name:'Object-Oriented Programming', description:'Classes, objects, inheritance and encapsulation.'},
  {id:'numpy-arrays', subject:'python-programming', difficulty:3, name:'NumPy Arrays', description:'N-dimensional arrays, vectorized operations and broadcasting.'},
  {id:'pandas-dataframes', subject:'python-programming', difficulty:3, name:'Pandas DataFrames', description:'Tabular data with DataFrames: selection, filtering, grouping and merging.'},
  {id:'relational-model', subject:'sql-databases', difficulty:1, name:'Relational Model', description:'Tables, rows, keys and relationships in relational databases.'},
  {id:'sql-select-basics', subject:'sql-databases', difficulty:1, name:'SQL SELECT Basics', description:'Querying data with SELECT, WHERE, ORDER BY and LIMIT.'},
  {id:'sql-joins', subject:'sql-databases', difficulty:2, name:'SQL Joins', description:'Combining tables with inner, left and other joins.'},
  {id:'sql-aggregation', subject:'sql-databases', difficulty:2, name:'SQL Aggregation', description:'Summarizing data with GROUP BY, HAVING and aggregate functions.'},
  {id:'subqueries-window-functions', subject:'sql-databases', difficulty:3, name:'Subqueries and Window Functions', description:'Nested queries, common table expressions and window functions.'},
  {id:'database-design-normalization', subject:'sql-databases', difficulty:3, name:'Database Design and Normalization', description:'Designing schemas, keys and normal forms to reduce redundancy.'},
  {id:'indexes-query-performance', subject:'sql-databases', difficulty:4, name:'Indexes and Query Performance', description:'Indexes, execution plans and techniques for faster queries.'},
  {id:'descriptive-statistics', subject:'statistics', difficulty:1, name:'Descriptive Statistics', description:'Mean, median, variance, quantiles and describing distributions of data.'},
  {id:'probability-basics', subject:'statistics', difficulty:2, name:'Probability Basics', description:'Events, conditional probability and independence.'},
  {id:'probability-distributions', subject:'statistics', difficulty:2, name:'Probability Distributions', description:'Discrete and continuous distributions including the normal distribution.'},
  {id:'sampling-estimation', subject:'statistics', difficulty:3, name:'Sampling and Estimation', description:'Sampling, the central limit theorem, confidence intervals and estimators.'},
  {id:'hypothesis-testing', subject:'statistics', difficulty:3, name:'Hypothesis Testing', description:'Null and alternative hypotheses, p-values and common tests.'},
  {id:'statistical-regression', subject:'statistics', difficulty:3, name:'Statistical Regression', description:'Linear regression as a statistical model, with inference on coefficients.'},
  {id:'bayes-theorem', subject:'statistics', difficulty:3, name:'Bayes Theorem', description:'Updating beliefs with Bayes theorem using prior and posterior distributions.'},
  {id:'vectors', subject:'linear-algebra', difficulty:1, name:'Vectors', description:'Vector spaces, dot products, norms and geometric interpretation.'},
  {id:'matrices', subject:'linear-algebra', difficulty:2, name:'Matrices', description:'Matrix operations, multiplication and linear transformations.'},
  {id:'linear-systems', subject:'linear-algebra', difficulty:2, name:'Systems of Linear Equations', description:'Solving systems of linear equations with elimination.'},
  {id:'determinants-inverses', subject:'linear-algebra', difficulty:3, name:'Determinants and Inverses', description:'Determinants, invertibility and matrix inverses.'},
  {id:'eigenvalues-eigenvectors', subject:'linear-algebra', difficulty:4, name:'Eigenvalues and Eigenvectors', description:'Eigen decomposition and its meaning for linear transformations.'},
  {id:'singular-value-decomposition', subject:'linear-algebra', difficulty:4, name:'Singular Value Decomposition', description:'SVD and low-rank approximation of matrices.'},
  {id:'ml-concepts', subject:'machine-learning', difficulty:2, name:'Machine Learning Concepts', description:'Supervised and unsupervised learning, features, labels and train-test splits.'},
  {id:'linear-regression-ml', subject:'machine-learning', difficulty:3, name:'Linear Regression for Prediction', description:'Fitting linear and polynomial regression models with least squares or gradient descent.'},
  {id:'logistic-regression', subject:'machine-learning', difficulty:3, name:'Logistic Regression', description:'Binary and multiclass classification with logistic models.'},
  {id:'model-evaluation', subject:'machine-learning', difficulty:3, name:'Model Evaluation', description:'Metrics, cross-validation and comparing models fairly.'},
  {id:'regularization-overfitting', subject:'machine-learning', difficulty:3, name:'Regularization and Overfitting', description:'Bias-variance trade-off, L1 and L2 regularization and early stopping.'},
  {id:'decision-trees-forests', subject:'machine-learning', difficulty:3, name:'Decision Trees and Random Forests', description:'Tree-based models, ensembles, bagging and random forests.'},
  {id:'clustering-kmeans', subject:'machine-learning', difficulty:3, name:'Clustering with k-means', description:'Unsupervised grouping of data with k-means and related methods.'},
  {id:'dimensionality-reduction-pca', subject:'machine-learning', difficulty:4, name:'Dimensionality Reduction with PCA', description:'Reducing dimensions with principal component analysis.'},
  {id:'feature-engineering', subject:'machine-learning', difficulty:3, name:'Feature Engineering', description:'Creating, encoding and scaling features for models.'},
  {id:'perceptron', subject:'neural-networks', difficulty:3, name:'Perceptron', description:'The artificial neuron and linear threshold classifiers.'},
  {id:'multilayer-perceptrons', subject:'neural-networks', difficulty:3, name:'Multilayer Perceptrons', description:'Feed-forward networks with hidden layers and activation functions.'},
  {id:'backpropagation-gradient-descent', subject:'neural-networks', difficulty:4, name:'Backpropagation and Gradient Descent', description:'Computing gradients through a network and updating weights.'},
  {id:'optimizers-training', subject:'neural-networks', difficulty:4, name:'Optimizers and Training Practice', description:'Optimizers, learning rates, batching and practical training techniques.'},
  {id:'convolutional-networks', subject:'neural-networks', difficulty:4, name:'Convolutional Neural Networks', description:'Convolutions, pooling and architectures for image data.'},
  {id:'sequence-models', subject:'neural-networks', difficulty:4, name:'Sequence Models', description:'Recurrent networks and LSTMs for sequential data.'},
  {id:'attention-transformers', subject:'neural-networks', difficulty:5, name:'Attention and Transformers', description:'Attention mechanisms and the transformer architecture.'},
  {id:'data-formats', subject:'data-engineering', difficulty:1, name:'Data Formats', description:'Working with CSV, JSON and columnar formats such as Parquet.'},
  {id:'etl-pipelines', subject:'data-engineering', difficulty:2, name:'ETL Pipelines', description:'Extracting, transforming and loading data between systems.'},
  {id:'data-cleaning-validation', subject:'data-engineering', difficulty:2, name:'Data Cleaning and Validation', description:'Detecting and fixing missing, duplicate and inconsistent data.'},
  {id:'data-warehousing', subject:'data-engineering', difficulty:3, name:'Data Warehousing', description:'Dimensional modeling and analytical storage.'},
  {id:'batch-processing', subject:'data-engineering', difficulty:3, name:'Batch Processing', description:'Processing large datasets in scheduled batches with distributed engines.'},
  {id:'workflow-orchestration', subject:'data-engineering', difficulty:3, name:'Workflow Orchestration', description:'Scheduling and monitoring dependent pipeline tasks.'},
  {id:'streaming-basics', subject:'data-engineering', difficulty:4, name:'Streaming Basics', description:'Event streams, windows and near real-time processing.'}
] AS row
MERGE (t:Topic {uid: $ns + '|topic-' + row.id})
SET t.id = 'topic-' + row.id, t.namespace = $ns, t.name = row.name, t.name_key = toLower(row.name),
    t.difficulty = row.difficulty, t.description = row.description, t.sample = true
WITH t, row
MATCH (s:Subject {uid: $ns + '|subject-' + row.subject})
MERGE (s)-[:CONTAINS_TOPIC]->(t);

// ---- prerequisites: [A, B] means A is a prerequisite of B (A -> B) ----
UNWIND [
  ['python-basics','control-flow'], ['python-basics','data-structures'], ['control-flow','functions-modules'],
  ['data-structures','functions-modules'], ['functions-modules','python-oop'], ['functions-modules','file-handling-errors'],
  ['data-structures','numpy-arrays'], ['functions-modules','numpy-arrays'], ['numpy-arrays','pandas-dataframes'],
  ['relational-model','sql-select-basics'], ['sql-select-basics','sql-joins'], ['sql-select-basics','sql-aggregation'],
  ['sql-joins','subqueries-window-functions'], ['sql-aggregation','subqueries-window-functions'],
  ['relational-model','database-design-normalization'], ['sql-joins','database-design-normalization'],
  ['database-design-normalization','indexes-query-performance'], ['sql-joins','indexes-query-performance'],
  ['probability-basics','probability-distributions'], ['descriptive-statistics','probability-distributions'],
  ['probability-distributions','sampling-estimation'], ['sampling-estimation','hypothesis-testing'],
  ['hypothesis-testing','statistical-regression'], ['descriptive-statistics','statistical-regression'],
  ['probability-basics','bayes-theorem'],
  ['vectors','matrices'], ['matrices','linear-systems'], ['linear-systems','determinants-inverses'],
  ['determinants-inverses','eigenvalues-eigenvectors'], ['eigenvalues-eigenvectors','singular-value-decomposition'],
  ['pandas-dataframes','ml-concepts'], ['descriptive-statistics','ml-concepts'], ['ml-concepts','linear-regression-ml'],
  ['statistical-regression','linear-regression-ml'], ['matrices','linear-regression-ml'],
  ['linear-regression-ml','logistic-regression'], ['ml-concepts','model-evaluation'],
  ['model-evaluation','regularization-overfitting'], ['linear-regression-ml','regularization-overfitting'],
  ['ml-concepts','decision-trees-forests'], ['ml-concepts','clustering-kmeans'],
  ['eigenvalues-eigenvectors','dimensionality-reduction-pca'], ['ml-concepts','dimensionality-reduction-pca'],
  ['pandas-dataframes','feature-engineering'], ['ml-concepts','feature-engineering'],
  ['logistic-regression','perceptron'], ['perceptron','multilayer-perceptrons'], ['matrices','multilayer-perceptrons'],
  ['multilayer-perceptrons','backpropagation-gradient-descent'], ['backpropagation-gradient-descent','optimizers-training'],
  ['regularization-overfitting','optimizers-training'], ['multilayer-perceptrons','convolutional-networks'],
  ['backpropagation-gradient-descent','convolutional-networks'], ['backpropagation-gradient-descent','sequence-models'],
  ['sequence-models','attention-transformers'], ['optimizers-training','attention-transformers'],
  ['file-handling-errors','data-formats'], ['data-formats','etl-pipelines'], ['sql-select-basics','etl-pipelines'],
  ['pandas-dataframes','data-cleaning-validation'], ['etl-pipelines','data-cleaning-validation'],
  ['sql-aggregation','data-warehousing'], ['database-design-normalization','data-warehousing'],
  ['etl-pipelines','data-warehousing'], ['etl-pipelines','batch-processing'], ['batch-processing','streaming-basics'],
  ['etl-pipelines','workflow-orchestration']
] AS e
MATCH (a:Topic {uid: $ns + '|topic-' + e[0]}), (b:Topic {uid: $ns + '|topic-' + e[1]})
MERGE (a)-[:PREREQUISITE_OF]->(b);

// ---- related topics (stored once; treated as undirected when queried) ----
UNWIND [
  ['pandas-dataframes','sql-aggregation'], ['pandas-dataframes','sql-joins'], ['statistical-regression','linear-regression-ml'],
  ['linear-systems','linear-regression-ml'], ['singular-value-decomposition','dimensionality-reduction-pca'],
  ['hypothesis-testing','model-evaluation'], ['bayes-theorem','logistic-regression'],
  ['clustering-kmeans','dimensionality-reduction-pca'], ['convolutional-networks','sequence-models'],
  ['indexes-query-performance','data-warehousing'], ['data-cleaning-validation','feature-engineering']
] AS e
MATCH (a:Topic {uid: $ns + '|topic-' + e[0]}), (b:Topic {uid: $ns + '|topic-' + e[1]})
MERGE (a)-[:RELATED_TO]->(b);

// ---- skills ----
UNWIND [
  {id:'python-coding', name:'Writing Python Code', description:'Writing clear, working Python programs.'},
  {id:'data-wrangling', name:'Data Wrangling and Cleaning', description:'Loading, reshaping and cleaning tabular data.'},
  {id:'sql-querying', name:'Querying Relational Data', description:'Writing SQL queries to retrieve and summarize data.'},
  {id:'database-design', name:'Designing Relational Schemas', description:'Modeling data in well-structured relational schemas.'},
  {id:'statistical-reasoning', name:'Statistical Reasoning', description:'Drawing and judging conclusions from data.'},
  {id:'matrix-computation', name:'Matrix Computation', description:'Working with vectors, matrices and decompositions.'},
  {id:'predictive-modeling', name:'Building Predictive Models', description:'Fitting machine learning models to data.'},
  {id:'model-validation', name:'Validating and Comparing Models', description:'Measuring and comparing model performance honestly.'},
  {id:'neural-network-training', name:'Training Neural Networks', description:'Building and training deep learning models.'},
  {id:'pipeline-engineering', name:'Building Data Pipelines', description:'Designing reliable data movement and processing workflows.'}
] AS row
MERGE (n:Skill {uid: $ns + '|skill-' + row.id})
SET n.id = 'skill-' + row.id, n.namespace = $ns, n.name = row.name, n.name_key = toLower(row.name),
    n.description = row.description, n.sample = true;

// ---- topic TEACHES skill: [topic, skill] ----
UNWIND [
  ['python-basics','python-coding'], ['control-flow','python-coding'], ['functions-modules','python-coding'],
  ['data-structures','python-coding'], ['python-oop','python-coding'], ['file-handling-errors','python-coding'],
  ['numpy-arrays','data-wrangling'], ['pandas-dataframes','data-wrangling'], ['data-cleaning-validation','data-wrangling'],
  ['feature-engineering','data-wrangling'],
  ['sql-select-basics','sql-querying'], ['sql-joins','sql-querying'], ['sql-aggregation','sql-querying'],
  ['subqueries-window-functions','sql-querying'], ['indexes-query-performance','sql-querying'],
  ['relational-model','database-design'], ['database-design-normalization','database-design'], ['data-warehousing','database-design'],
  ['descriptive-statistics','statistical-reasoning'], ['probability-basics','statistical-reasoning'],
  ['probability-distributions','statistical-reasoning'], ['sampling-estimation','statistical-reasoning'],
  ['hypothesis-testing','statistical-reasoning'], ['statistical-regression','statistical-reasoning'],
  ['bayes-theorem','statistical-reasoning'],
  ['vectors','matrix-computation'], ['matrices','matrix-computation'], ['linear-systems','matrix-computation'],
  ['determinants-inverses','matrix-computation'], ['eigenvalues-eigenvectors','matrix-computation'],
  ['singular-value-decomposition','matrix-computation'],
  ['ml-concepts','predictive-modeling'], ['linear-regression-ml','predictive-modeling'], ['logistic-regression','predictive-modeling'],
  ['decision-trees-forests','predictive-modeling'], ['clustering-kmeans','predictive-modeling'],
  ['dimensionality-reduction-pca','predictive-modeling'], ['feature-engineering','predictive-modeling'],
  ['model-evaluation','model-validation'], ['regularization-overfitting','model-validation'], ['hypothesis-testing','model-validation'],
  ['perceptron','neural-network-training'], ['multilayer-perceptrons','neural-network-training'],
  ['backpropagation-gradient-descent','neural-network-training'], ['optimizers-training','neural-network-training'],
  ['convolutional-networks','neural-network-training'], ['sequence-models','neural-network-training'],
  ['attention-transformers','neural-network-training'],
  ['data-formats','pipeline-engineering'], ['etl-pipelines','pipeline-engineering'], ['batch-processing','pipeline-engineering'],
  ['workflow-orchestration','pipeline-engineering'], ['streaming-basics','pipeline-engineering']
] AS e
MATCH (t:Topic {uid: $ns + '|topic-' + e[0]}), (s:Skill {uid: $ns + '|skill-' + e[1]})
MERGE (t)-[:TEACHES]->(s);

// ---- learning resources (placeholders) and the topics that RECOMMEND them; rank 1 = primary ----
UNWIND [
  {id:'py-basics-tutorial', name:'Sample Tutorial: Python Variables, Types and Operators', type:'tutorial', level:'beginner', hours:3, rank:1, topics:['python-basics']},
  {id:'py-control-exercises', name:'Sample Exercises: Conditionals and Loops', type:'exercise', level:'beginner', hours:2, rank:1, topics:['control-flow']},
  {id:'py-functions-reading', name:'Sample Reading: Writing Reusable Functions and Modules', type:'reading', level:'beginner', hours:2, rank:1, topics:['functions-modules']},
  {id:'py-structures-exercises', name:'Sample Exercises: Lists, Dictionaries and Sets', type:'exercise', level:'beginner', hours:3, rank:1, topics:['data-structures']},
  {id:'py-files-tutorial', name:'Sample Tutorial: Reading Files and Handling Errors', type:'tutorial', level:'intermediate', hours:2, rank:1, topics:['file-handling-errors']},
  {id:'py-oop-reading', name:'Sample Reading: Classes and Objects', type:'reading', level:'intermediate', hours:3, rank:1, topics:['python-oop']},
  {id:'numpy-tutorial', name:'Sample Tutorial: NumPy Arrays and Broadcasting', type:'tutorial', level:'intermediate', hours:3, rank:1, topics:['numpy-arrays']},
  {id:'pandas-tutorial', name:'Sample Tutorial: Working with Pandas DataFrames', type:'tutorial', level:'intermediate', hours:4, rank:1, topics:['pandas-dataframes']},
  {id:'pandas-project', name:'Sample Project: Exploring a Tabular Dataset', type:'project', level:'intermediate', hours:6, rank:2, topics:['pandas-dataframes','descriptive-statistics','data-cleaning-validation']},
  {id:'sql-relational-reading', name:'Sample Reading: Tables, Keys and Relationships', type:'reading', level:'beginner', hours:2, rank:1, topics:['relational-model']},
  {id:'sql-select-tutorial', name:'Sample Tutorial: Your First SQL Queries', type:'tutorial', level:'beginner', hours:3, rank:1, topics:['sql-select-basics']},
  {id:'sql-joins-exercises', name:'Sample Exercises: Joining Tables', type:'exercise', level:'intermediate', hours:3, rank:1, topics:['sql-joins']},
  {id:'sql-aggregation-tutorial', name:'Sample Tutorial: Grouping and Aggregating Data', type:'tutorial', level:'intermediate', hours:3, rank:1, topics:['sql-aggregation']},
  {id:'sql-advanced-reading', name:'Sample Reading: Subqueries and Window Functions', type:'reading', level:'advanced', hours:4, rank:1, topics:['subqueries-window-functions']},
  {id:'db-design-reading', name:'Sample Reading: Normalization Step by Step', type:'reading', level:'intermediate', hours:3, rank:1, topics:['database-design-normalization']},
  {id:'db-index-tutorial', name:'Sample Tutorial: Reading Query Plans and Using Indexes', type:'tutorial', level:'advanced', hours:3, rank:1, topics:['indexes-query-performance']},
  {id:'stats-descriptive-tutorial', name:'Sample Tutorial: Summarizing Data with Descriptive Statistics', type:'tutorial', level:'beginner', hours:3, rank:1, topics:['descriptive-statistics']},
  {id:'stats-probability-reading', name:'Sample Reading: Introduction to Probability', type:'reading', level:'beginner', hours:3, rank:1, topics:['probability-basics','bayes-theorem']},
  {id:'stats-distributions-exercises', name:'Sample Exercises: Common Probability Distributions', type:'exercise', level:'intermediate', hours:3, rank:1, topics:['probability-distributions']},
  {id:'stats-sampling-reading', name:'Sample Reading: Sampling and Confidence Intervals', type:'reading', level:'intermediate', hours:3, rank:1, topics:['sampling-estimation']},
  {id:'stats-hypothesis-tutorial', name:'Sample Tutorial: Hypothesis Tests in Practice', type:'tutorial', level:'intermediate', hours:4, rank:1, topics:['hypothesis-testing']},
  {id:'stats-regression-reading', name:'Sample Reading: Linear Regression for Inference', type:'reading', level:'intermediate', hours:4, rank:1, topics:['statistical-regression']},
  {id:'la-vectors-tutorial', name:'Sample Tutorial: Vectors and Dot Products', type:'tutorial', level:'beginner', hours:2, rank:1, topics:['vectors']},
  {id:'la-matrices-exercises', name:'Sample Exercises: Matrix Operations', type:'exercise', level:'beginner', hours:3, rank:1, topics:['matrices','linear-systems']},
  {id:'la-inverse-reading', name:'Sample Reading: Determinants and Inverses', type:'reading', level:'intermediate', hours:3, rank:1, topics:['determinants-inverses']},
  {id:'la-eigen-tutorial', name:'Sample Tutorial: Eigenvalues and Eigenvectors', type:'tutorial', level:'advanced', hours:4, rank:1, topics:['eigenvalues-eigenvectors']},
  {id:'la-svd-reading', name:'Sample Reading: Singular Value Decomposition', type:'reading', level:'advanced', hours:3, rank:1, topics:['singular-value-decomposition']},
  {id:'ml-intro-tutorial', name:'Sample Tutorial: Your First Machine Learning Model', type:'tutorial', level:'beginner', hours:4, rank:1, topics:['ml-concepts']},
  {id:'ml-regression-exercises', name:'Sample Exercises: Fitting Regression Models', type:'exercise', level:'intermediate', hours:4, rank:1, topics:['linear-regression-ml']},
  {id:'ml-classification-tutorial', name:'Sample Tutorial: Classification with Logistic Regression', type:'tutorial', level:'intermediate', hours:4, rank:1, topics:['logistic-regression']},
  {id:'ml-evaluation-reading', name:'Sample Reading: Evaluating Models with Cross-Validation', type:'reading', level:'intermediate', hours:3, rank:1, topics:['model-evaluation','regularization-overfitting']},
  {id:'ml-trees-tutorial', name:'Sample Tutorial: Decision Trees and Random Forests', type:'tutorial', level:'intermediate', hours:4, rank:1, topics:['decision-trees-forests']},
  {id:'ml-clustering-exercises', name:'Sample Exercises: Clustering with k-means', type:'exercise', level:'intermediate', hours:3, rank:1, topics:['clustering-kmeans']},
  {id:'ml-pca-tutorial', name:'Sample Tutorial: Dimensionality Reduction with PCA', type:'tutorial', level:'advanced', hours:3, rank:1, topics:['dimensionality-reduction-pca']},
  {id:'ml-features-reading', name:'Sample Reading: Feature Engineering Patterns', type:'reading', level:'intermediate', hours:3, rank:1, topics:['feature-engineering']},
  {id:'ml-project', name:'Sample Project: End-to-End Prediction Workflow', type:'project', level:'advanced', hours:10, rank:2, topics:['ml-concepts','model-evaluation','feature-engineering','logistic-regression']},
  {id:'nn-perceptron-tutorial', name:'Sample Tutorial: Building a Perceptron from Scratch', type:'tutorial', level:'intermediate', hours:3, rank:1, topics:['perceptron']},
  {id:'nn-mlp-tutorial', name:'Sample Tutorial: Feed-Forward Networks', type:'tutorial', level:'advanced', hours:4, rank:1, topics:['multilayer-perceptrons']},
  {id:'nn-backprop-reading', name:'Sample Reading: Backpropagation Explained', type:'reading', level:'advanced', hours:4, rank:1, topics:['backpropagation-gradient-descent']},
  {id:'nn-optim-reading', name:'Sample Reading: Optimizers and Learning Rates', type:'reading', level:'advanced', hours:3, rank:1, topics:['optimizers-training']},
  {id:'nn-cnn-tutorial', name:'Sample Tutorial: Convolutional Networks for Images', type:'tutorial', level:'advanced', hours:5, rank:1, topics:['convolutional-networks']},
  {id:'nn-seq-reading', name:'Sample Reading: Recurrent Networks and Sequences', type:'reading', level:'advanced', hours:4, rank:1, topics:['sequence-models']},
  {id:'nn-attention-reading', name:'Sample Reading: Attention and Transformers', type:'reading', level:'advanced', hours:5, rank:1, topics:['attention-transformers']},
  {id:'de-formats-reading', name:'Sample Reading: Choosing a Data File Format', type:'reading', level:'beginner', hours:2, rank:1, topics:['data-formats']},
  {id:'de-etl-tutorial', name:'Sample Tutorial: Building a Small ETL Pipeline', type:'tutorial', level:'intermediate', hours:5, rank:1, topics:['etl-pipelines']},
  {id:'de-warehouse-reading', name:'Sample Reading: Dimensional Modeling Basics', type:'reading', level:'intermediate', hours:4, rank:1, topics:['data-warehousing']},
  {id:'de-batch-tutorial', name:'Sample Tutorial: Batch Processing at Scale', type:'tutorial', level:'advanced', hours:4, rank:1, topics:['batch-processing']},
  {id:'de-orchestration-tutorial', name:'Sample Tutorial: Scheduling Pipelines with an Orchestrator', type:'tutorial', level:'intermediate', hours:3, rank:1, topics:['workflow-orchestration']},
  {id:'de-streaming-reading', name:'Sample Reading: Introduction to Stream Processing', type:'reading', level:'advanced', hours:3, rank:1, topics:['streaming-basics']},
  {id:'de-quality-exercises', name:'Sample Exercises: Validating Data Quality', type:'exercise', level:'intermediate', hours:3, rank:1, topics:['data-cleaning-validation']}
] AS row
MERGE (r:LearningResource {uid: $ns + '|resource-' + row.id})
SET r.id = 'resource-' + row.id, r.namespace = $ns, r.name = row.name, r.name_key = toLower(row.name),
    r.type = row.type, r.level = row.level, r.estimated_hours = row.hours, r.sample = true
WITH r, row
UNWIND row.topics AS topic_id
MATCH (t:Topic {uid: $ns + '|topic-' + topic_id})
MERGE (t)-[rec:RECOMMENDS]->(r)
SET rec.rank = row.rank;
