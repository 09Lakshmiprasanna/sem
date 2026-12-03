# sem
# College Admission Prediction System

🚀 **Live Project:** [Click here to open the College Admission Prediction System](https://academic-admission-prediction.streamlit.app)

Machine Learning Based College Admission Analysis.

# A ML-Driven Academic Admission System with Predictive Student Profiling

## 1. Project Title and Description

**Project Title:** A ML-Driven Academic Admission System with Predictive Student Profiling

**Description:**

The Academic Admission Prediction System is a machine learning-based application developed to predict students' admission chances and admission status based on their academic performance and personal profile information.

The system uses two separate datasets and applies regression and classification algorithms to generate predictions. It provides an interactive web interface developed using Python and Streamlit.

The application helps students understand their admission profiles through predictions, data analysis, and graphical visualizations.

**Live Application:**  
https://academic-admission-prediction.streamlit.app

**GitHub Repository:**  
https://github.com/09Lakshmiprasanna/sem

## 2. Objectives

- To develop a machine learning-based academic admission prediction system.
- To predict students' admission chances based on academic performance.
- To predict student admission status using classification techniques.
- To analyze important factors influencing admission predictions.
- To provide an interactive and user-friendly web application.
- To display prediction results through graphical visualizations.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application development |
| Pandas | Dataset handling and data processing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning model development |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Git | Version control |
| GitHub | Source code hosting |
| Streamlit Community Cloud | Application deployment |

### Machine Learning Algorithms

1. **Linear Regression:** Used to predict the admission chance of students.
2. **Logistic Regression:** Used to predict student admission status.

## 4. Software Requirements

### Hardware Requirements
- Computer or laptop
- Minimum 4 GB RAM recommended
- Internet connection

### Software Requirements
1. Operating System: Windows 10/11 or Linux
2. Programming Language: Python
3. IDE: Visual Studio Code
4. Framework: Streamlit
5. Version Control: Git and GitHub
6. Deployment Platform: Streamlit Community Cloud

### Python Libraries
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## 5. Installation and Execution Instructions

### Step 1: Install Python
Download and install Python from:
https://www.python.org/downloads/

### Step 2: Install Visual Studio Code
Download VS Code from:
https://code.visualstudio.com/

### Step 3: Clone the GitHub Repository

Open the VS Code terminal and execute:

```bash
git clone https://github.com/09Lakshmiprasanna/sem.git
```

### Step 4: Open the Project Folder

```bash
cd sem
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

### Step 7: Open the Application

After execution, Streamlit displays a local URL in the terminal.

Open the URL in a web browser to access the application.

## 6. Dataset Details

The project uses two separate datasets for different prediction tasks. The datasets are not merged.

### Dataset 1: Admission Chance Prediction

**File Name:** admission_data.csv

- Number of Records: 500
- Number of Attributes: 8
- Target Variable: Chance of Admit

**Attributes:**
- GRE Score
- TOEFL Score
- University Rating
- SOP
- LOR Rating
- CGPA
- Research
- Chance of Admit

**Purpose:** This dataset is used to train the Linear Regression model to predict students' admission chances.

### Dataset 2: Admission Status Prediction

**File Name:** genz_college_admission_prediction_small.csv.gz

- Reduced compressed sample of the original dataset
- Up to 100,000 records
- Target Variable: admission_status

**Attributes include:**
- Gender
- State
- Age
- Family Income
- High School GPA
- SAT Score
- ACT Score
- Attendance Rate
- AP Courses
- Extracurricular Count
- Volunteer Hours
- Leadership Positions
- Coding Projects
- Social Media Hours
- Online Certifications
- Essay Score
- Recommendation Score
- Interview Score

**Purpose:** This dataset is used to train the Logistic Regression model to predict student admission status.

## 7. Expected Output

The application provides three main sections:

### 1. Admission Chance Prediction
- Accepts academic details such as GRE, TOEFL, CGPA, and university rating.
- Predicts the student's admission chance.
- Displays the prediction as a percentage.

### 2. Admission Status Prediction
- Accepts student academic and personal profile details.
- Predicts the student's admission status.
- Displays the classification result.

### 3. Project Analysis
- Displays data analysis graphs.
- Shows correlation heatmaps.
- Displays feature importance charts.
- Shows actual versus predicted values and classification analysis.

### Model Performance
The regression module currently displays an R² score of 82.19% on the training data.

## 8. Team Member Details

- **Student Name:** R.LAKSHMI PRASANNA 
- **Roll Number:** [Y26MC20056]
- **Department:** Master of Computer Applications (MCA)
- **College Name:** [ACHARYA NAGA ARJUNA UNIVERSITY]
- **Project Guide:** [A.PUSHPA LATHA]

## Conclusion

The ML-Driven Academic Admission System demonstrates how machine learning can be used for academic admission analysis and predictive student profiling. By combining regression and classification techniques with an interactive Streamlit application, the system provides students with useful admission-related predictions and visual insights.
