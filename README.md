# AI Research Intelligence Agent for Business Insight Translation

---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle   | Contribution                                                                 |
|------------------|-----------------|------------------------------------------------------------------------------|
| Sidney Wai       | @sidesbutgithub | Backend, Data Preparation, Pipeline Engineering overall project coordination |
| Caitlyn Kim      | @caitlynahrikim | Data Exploration, Dataset Documentation, Chunking                             |
| Arjun Haldiya    | @ArjunHaldiya   | Exploratory data analysis (EDA), Prompt engineering                          |
| Chris Baffour    | @ChrisBaffour   | Frontend, Ideation                                                           |

---

## 🎯 **Project Highlights**

- Developed a Retrieval Augmented Generation (RAG) tool using Langchain and Streamlit to synthesize buisness insights from AI research papers
- Achieved 100% Evidence@k and 0.93 MRR (Mean Reciprocal Rank), demonstrating accuracy and reliability of the model for KPMG users
- Summarized paper insights with citations to allow for human-in-loop review and accountability
- Generated actionable buisness plans to inform buisness decisions at KPMG
- Made chain components fully intechangeable to allow for easy scaling or adaptation as specific business needs vary

---

## 👩🏽‍💻 **Setup and Installation**

### 1. Installation
Clone the repository
```
git clone https://github.com/Break-Through-Tech/KPMG-1A-ai-research-intelligence-agent-for-business-insight-translation.git KPMG-AI-Agent
```
### 2. Install dependencies
Create and activate virtual environment to store dependencies (activate command may differ with python version)  
You will have to reactive the virtual environment whenever you want to run the project
```
python -m venv ./.venv
source ./.venv/Scripts/activate
```
Install project dependencies
```
pip install -r requirements.txt
```
### 3. Setting up environment variables
Create a file named `.env`, add a Google API key in the file as `GOOGLE_API_KEY=<your api key>`
### 4. Running the web app
The project has been designed to run locally on a uvicorn server using streamlit, run the following command in terminal from root dir of project.
```
streamlit run app.py
```
### 5. Running evaluation pipeline (Optional)

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

### Dataset
 
| | |
|---|---|
| **Origin** | 5 arXiv research preprints (IDs 2608.20316v1 to 2608.20331v1) provided by KPMG. We chose to prove the method on a small corpus first, then scale. |
| **Format and size** | PDF, 13.6 MB, 104 pages, about 382,000 characters (about 60,000 words) |
| **Type** | Unstructured scientific text: abstracts, methods, results, equations, tables |
| **Topics** | Model routing, agent benchmarking, task-model induction, travel behavior modeling, medical reward learning |
| **Scope** | Public research only. No PII, client, or internal data. |

<img width="1760" height="704" alt="corpus_profile" src="https://github.com/user-attachments/assets/9b119b0e-2776-4af5-8a72-e0ada75d044d" />
 
### Preprocessing approach
 
- **Parsing and metadata.** We extract text page by page, so every chunk keeps its paper ID and page number for citations such as `[2608.20316v1 p.3]`. We also checked the average length of standard research sections (Methods, Results, Limitations) to guide chunk design.
- **Fixing vanishing spaces.** The default PDF extraction merged adjacent words in several papers (for example "AdamFisch?,ShubhenduTrivedi"). Loosening the word-spacing setting (`x_tolerance` from 3 to 1.5) restored normal spacing.
- **Chunking.** Final setting: fixed 1,000-character chunks with 200 overlap, which gives 499 chunks (485 before the spacing fix). We also tried section-aware splitting on common headings (Introduction, Conclusion) and sentence-based splitting. Neither beat fixed windows, and 500-character chunks were clearly worse (MRR 0.74 vs 0.90).
- **Indexing.** Chunks are embedded with `all-MiniLM-L6-v2` and stored in ChromaDB, which also keeps the metadata tags.
 
<img width="1200" height="704" alt="extraction_fix" src="https://github.com/user-attachments/assets/6d10a96d-4d6f-4678-a918-26ed60fab45e" />


### Insights from EDA
 
- **Unstructured text is messy.** Word merging varied a lot by paper, with average token length as high as 9.3 characters before the fix, against about 5 afterward.
- **Cleaner text helped generation.** Mean LLM-judge faithfulness rose from 2.93 to 3.93 (1 to 5) after the fix. This comes from a small, noisy judge and a single run, so treat it as encouraging, not confirmed.
- **Papers are uneven in length.** They range from 9 pages (65 chunks) to 28 pages (121 chunks), so some papers contribute far more chunks to the index.
- **The papers are topically distinct.** The right paper is easy to find, so document-level recall hit 100% for every configuration. A stricter chunk-level check (the passage must come from the right paper and contain a key phrase) was needed to compare settings.

 
### Challenges and assumptions
 
- **Small corpus.** Five papers means results are indicative, not statistically robust. Scaling is listed under Next Steps.
- **Topic coverage.** Some of our 25 persona questions (for example RAG chunking and reranking) fall outside the five papers' topics, so we expect the tool to correctly answer "Not found" for them.
- **Text only.** Equations, tables, and figures are flattened to plain text.
- **Preprints.** arXiv papers are not necessarily peer reviewed, so findings should be framed as early research.
 
*Reproduce with `python notebooks/data_ingestion.py`. Full details are in [`docs/evaluation_findings.md`](docs/evaluation_findings.md).*

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**


Future iterations of our RAG prototype can be developed in the following areas to build on our current prototype and prepare it for wider enterprise deployment at KPMG:

- **Scale to More Sources:** Increase the number of papers in the knowledge base from the initial 5 arXiv papers to larger research repositories, internal KPMG whitepapers, and automated feeds of newly published AI literature.
- **Additional User Personas & Prompt Variants:** Add custom prompt templates and output formats for various KPMG user personas (e.g., tax, audit, risk & compliance, sector-specific consulting teams).
- **Automated Critic Loops:** Add a second LLM to review the briefing that has been generated and provide the user with feedback on whether it is accurate, complete, and follows KPMG guidelines.
- **More Advanced Generation Models & Deployment Options:** Compare larger frontier models with smaller local models, and explore the tradeoff between cloud deployment and self-hosted deployment, considering inference speed, cost, and enterprise data privacy.
- **Frontend & Feedback Integration:** Integrate the Human-in-the-Loop review sliders from the Streamlit dashboard with persistent storage (`results.csv`) for continued evaluation tracking, and display complete retrieved chunk excerpts within the audit trail expanders.

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
