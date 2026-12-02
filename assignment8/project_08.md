# Warmup 08: Cloud Concepts

## Question 1
Cloud computing is pay-as-you-go: you rent computing resources (storage, processing power, networking) from a provider and pay for what you use. Owning servers means buying and maintaining the hardware yourself, including capacity sized for peak demand that sits idle most of the time.

## Question 2
Vertical scaling means upgrading a single machine (more CPU, RAM, or a bigger GPU). Horizontal scaling means adding more machines and splitting the work across them.

- Vertical example: a model training job that is too slow on one machine, where a bigger GPU and more RAM fix it.
- Horizontal example: a service with unpredictable traffic spikes, where extra instances are added during the spike and removed afterward.

Scenarios:
- Viral launch (1,000 to 100,000 users): horizontal scaling, because the cloud can add instances automatically when traffic spikes and remove them when it quiets down.
- Slow model training: vertical scaling, because the fix is a more powerful single machine (faster GPU, more RAM).
- Pipeline going from 10 to 10,000 files: horizontal scaling, because the work can be split across multiple machines.

## Question 3
Classifications:
- Gmail: SaaS. It is an application someone else builds, runs, and maintains, and you just log in.
- Azure Virtual Machines: IaaS. The lesson lists it as an example; you get a raw VM and manage everything from the OS up.
- AWS S3: not classified in the lessons, which list it only as object storage. (Outside the lessons: IaaS, since it is a raw storage resource.)
- GitHub Codespaces: not covered in the lessons. (Outside the lessons: PaaS, since GitHub manages the infrastructure and you bring your code.)
- Snowflake: the lesson calls it a managed data platform, not one of these four categories. (Outside the lessons: SaaS.)
- Supabase: BaaS. It gives application-level primitives (database, authentication, file storage) pre-wired and accessible via API.

Definitions:
- IaaS: the provider gives you raw resources (VM, storage, network). Example: Azure Virtual Machines. I manage everything from the OS up: OS, software, environment configuration, and security updates.
- PaaS: the provider manages the infrastructure and I bring my own code. Example: Azure App Service. I manage my code and configuration.
- SaaS: an application someone else builds, runs, and maintains. Example: Gmail. I manage almost nothing.

## Question 4
A managed data platform (Databricks, Snowflake) is a curated layer on top of a cloud provider that pre-wires the pieces for data and analytics workloads. Databricks runs on AWS, GCP, or Azure rather than being a separate cloud. Using a provider directly gives the full toolkit, but I assemble the stack myself, which takes time and expertise.
- Gain: a much faster start with large-scale data processing and machine learning.
- Give up: some flexibility, and potentially pay higher costs.

## Question 5
The cloud is probably not the right choice when the dataset fits comfortably on a single machine and there are no massive compute demands. Local processing is often faster and cheaper then, especially for an initial prototype.

# Part 2: Cloud Landscape

## Question 1
- AWS: the oldest and largest provider, with the broadest service catalog. It is likely used by large enterprises, startups, and nonprofits with engineering staff.
- Google Cloud Platform (GCP): strongest in data and machine learning. It is likely used by organizations doing large-scale analytics or ML infrastructure.
- Microsoft Azure: dominant in enterprise and government because of its integration with Windows, Active Directory, and Microsoft 365. It is likely used by large nonprofits and public-sector organizations that already have Microsoft agreements.

## Question 2
- Access: Azure requires organizational provisioning (joining a tenant, waiting for an invitation), which can block students for days. Supabase accounts are self-provisioned in under two minutes.
- Pedagogical fit: Azure Blob Storage holds opaque files organized by path, while Supabase holds rows and columns in a relational database. Querying structured data is a more transferable skill.
- Pipeline coherence: the raw and enriched zones of the pipeline become two related tables, which makes each stage easy to inspect and debug.

Reflection: A tool should be evaluated on more than its features. I should ask how quickly I can get access and start working, whether it fits what I need to learn or build, and how well its structure matches my project. The lesson says Supabase is not the right tool for every job, so the choice depends on the project.

## Question 3
1. 10 TB of image files retrieved by filename: object storage, e.g. AWS S3.
2. A four-hour GPU training job: ML platform, e.g. AWS SageMaker.
3. A web API that scales with traffic: serverless compute, e.g. AWS Lambda.
4. Sending structured data to an LLM and getting text back: LLM API, e.g. Azure OpenAI.

## Question 4
Project: a tool that collects public transit delay reports, summarizes each one with an LLM, and stores the results for querying.

Stack:
- Supabase (managed relational DB) stores the raw and summarized records.
- AWS Lambda (serverless compute) runs the collection code.
- Azure OpenAI (LLM API) writes the summaries.

Benefit of consolidating: fewer accounts, bills, and credentials to manage, and everything works together. The lesson does not list this benefit, so it is my own reasoning.

What I would give up: the best-fitting service in each category. The lesson says some services have no equivalent elsewhere, such as Azure OpenAI, and Supabase's relational database is its core product. Consolidating would mean using whatever the single provider offers in those categories.