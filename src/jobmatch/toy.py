"""A tiny hand-written corpus for unit tests and quick manual checks (no LLM, no data files)."""

from jobmatch.schemas import Job


def _job(i, family, title, seniority, description, skills, tag) -> Job:
    return Job(id=f"toy-{i}", family=family, title=title, company="Acme", seniority=seniority,
               description=description, required_skills=skills, tag=tag)


TOY_JOBS: list[Job] = [
    _job(1, "python_backend", "Backend Engineer (Python)", "mid",
         "Build APIs with Django REST, run background tasks on Celery and Redis, "
         "and tune PostgreSQL queries.",
         ["Django REST", "Celery", "Redis", "PostgreSQL"], "literal"),
    _job(2, "python_backend", "Backend Engineer", "mid",
         "Design asynchronous backend services in Python, manage message queues and "
         "relational databases, and own REST API design.",
         ["Python", "queues", "SQL"], "descriptive"),
    _job(3, "python_backend", "Data Analyst", "mid",
         "Build weekly reports using Python and SQL. Present dashboards to the sales team.",
         ["Python", "SQL", "Excel"], "buzzword_decoy"),
    _job(4, "frontend", "Frontend Engineer", "mid",
         "Ship component-based user interfaces with React and TypeScript, managed with Redux.",
         ["React", "TypeScript", "Redux"], "literal"),
    _job(5, "devops_sre", "Site Reliability Engineer", "senior",
         "Run Kubernetes clusters, manage infrastructure with Terraform, and monitor with Prometheus.",
         ["Kubernetes", "Terraform", "Prometheus"], "literal"),
    _job(6, "ml_engineer", "Machine Learning Engineer", "senior",
         "Train and deploy models with PyTorch, track experiments with MLflow.",
         ["PyTorch", "MLflow", "Airflow"], "literal"),
    _job(7, "java_backend", "Backend Engineer (Java)", "senior",
         "Develop enterprise services with Spring Boot and Hibernate, messaging over RabbitMQ.",
         ["Spring Boot", "Hibernate", "RabbitMQ"], "literal"),
    _job(8, "appsec", "Application Security Engineer", "mid",
         "Find vulnerabilities in web applications, review code, and run threat modeling sessions.",
         ["OWASP", "Burp Suite", "threat modeling"], "descriptive"),
]
