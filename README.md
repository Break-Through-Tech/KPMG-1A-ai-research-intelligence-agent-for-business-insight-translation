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

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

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
