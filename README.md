Markdown
# Medio_helper

Medio_helper (Medipredict AI) is an AI-powered health screening and prediction system. It features a machine learning backend for medical predictions and an interactive web-based frontend.

## Tech Stack
This project is built using the following Python libraries:
* **pandas**: For data manipulation and analysis.
* **scikit-learn**: For training and utilizing the machine learning model.
* **streamlit**: For building the interactive web frontend.
* **requests**: For handling API requests and web communication.
* **joblib**: For saving, loading, and serializing the trained model.

## Project Structure
* `medipredict-ai/frontend/app.py`: The main Streamlit user interface.
* `medipredict-ai/backend/train_model.py`: Script to train the scikit-learn model using the dataset.
* `medipredict-ai/backend/prediction.py`: Core logic for making medical predictions using the trained model.
* `medipredict-ai/backend/model.pkl`: The serialized, pre-trained machine learning model.
* `medipredict-ai/data/dataset.csv`: The dataset used for training and evaluating the model.
* `medipredict-ai/requirements.txt`: The list of Python dependencies.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YourUsername/Medio_helper.git](https://github.com/YourUsername/Medio_helper.git)
   cd Medio_helper/medipredict-ai
Install dependencies:
Ensure you have Python installed, then install the required libraries:

Bash
pip install -r requirements.txt
Run the application:
Since the frontend is built with Streamlit, you can launch the interactive app by running:

Bash
streamlit run frontend/app.py
Model Training (Optional)
If you wish to retrain the model with updated or new data in dataset.csv, navigate to the medipredict-ai folder and run the training script:

Bash
python backend/train_model.py
This will generate a new model.pkl file in the backend directory.

Author
Bala D. 