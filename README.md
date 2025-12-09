# Blood Group Detection Using Fingerprint

## Overview
This project is a web-based application for detecting blood groups from fingerprint images using deep learning. It leverages a Convolutional Neural Network (CNN) trained on a dataset of fingerprint images to predict blood groups (A+, A-, B+, B-, O+, O-, AB+, AB-). The application provides a user-friendly interface for registration, login, and blood group prediction.

## Features
- **User Authentication**: Secure user registration and login system using Flask-Login and Flask-Bcrypt.
- **Fingerprint Capture**: Capture fingerprint images via webcam using the Mantra MFS100 SDK or upload images.
- **Blood Group Prediction**: Real-time prediction using a pre-trained TensorFlow model.
- **Responsive UI**: Modern, responsive web interface built with HTML, CSS, and JavaScript.
- **Database**: SQLite database for user management.

## Technologies Used
- **Backend**: Flask (Python web framework)
- **Frontend**: HTML, CSS, JavaScript
- **Machine Learning**: TensorFlow, Keras
- **Image Processing**: OpenCV, Pillow
- **Database**: SQLAlchemy, SQLite
- **Authentication**: Flask-Login, Flask-Bcrypt
- **Other**: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn

## Installation

### Prerequisites
- Python 3.7 or higher
- Webcam (for fingerprint capture)
- Mantra MFS100 fingerprint scanner (optional, for hardware capture)

### Steps
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/blood-group-detection.git
   cd blood-group-detection
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set Up the Database**:
   The database will be created automatically when you run the app. If needed, you can initialize it manually:
   ```bash
   python -m flask shell
   >>> from app import db
   >>> db.create_all()
   ```

5. **Run the Application**:
   ```bash
   python app.py
   ```
   The app will run on `http://localhost:5000`.

## Usage

1. **Register**: Create a new account on the registration page.
2. **Login**: Log in with your credentials.
3. **Home**: Navigate to the home page for an overview.
4. **Detect Blood Group**: Go to the "Detect Blood Group" page.
   - Capture a fingerprint using the webcam or upload an image.
   - The app will process the image and display the predicted blood group.
5. **About**: Learn more about the methodology and project details.

## Dataset
The dataset consists of fingerprint images categorized into 8 blood groups: A+, A-, B+, B-, O+, O-, AB+, AB-. Images are stored in the `fingerprint_dataset/` directory, with subdirectories for each blood group.

- **Size**: Approximately 6000 images.
- **Format**: BMP images, resized to 64x64 pixels for model input.

## Model Training
The CNN model is trained using the script in `training.py`. Key steps include:
- Data preprocessing and augmentation.
- Oversampling to balance classes.
- Training with Adam optimizer.
- Evaluation with accuracy metrics and confusion matrix.

To retrain the model:
1. Ensure the dataset is in `fingerprint_dataset/`.
2. Run `python training.py`.
3. The trained model will be saved as `model/my_model.h5`.

## Project Structure
```
blood-group-detection/
├── app.py                 # Main Flask application
├── predictions.py         # Prediction script
├── training.py            # Model training script
├── requirements.txt       # Python dependencies
├── pyvenv.cfg             # Virtual environment config
├── fingerprint_dataset/   # Dataset directory
│   ├── A_neg/
│   ├── A_pos/
│   └── ...
├── instance/
│   └── users.db           # SQLite database
├── model/
│   └── my_model.h5        # Trained model
├── static/                # Static files (CSS, JS, images)
│   ├── styles.css
│   ├── script.js
│   ├── about.css
│   ├── home.css
│   ├── login.css
│   ├── register.css
│   └── images/
├── templates/             # HTML templates
│   ├── index.html
│   ├── home.html
│   ├── about.html
│   ├── login.html
│   ├── register.html
│   ├── forgot_password.html
│   └── reset_password.html
└── README.md              # This file
```

## API Endpoints
- `GET /`: Login page
- `POST /login`: User login
- `GET /register`: Registration page
- `POST /register`: User registration
- `GET /home`: Home page (authenticated)
- `GET /index`: Detection page (authenticated)
- `POST /predict`: Blood group prediction
- `GET /about`: About page (authenticated)
- `POST /logout`: User logout

## Contributing
Contributions are welcome! Please fork the repository and submit a pull request.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments
- Dataset sourced from fingerprint images for blood group classification.
- Inspired by advancements in biometric and medical AI applications.
