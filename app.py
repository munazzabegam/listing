import sqlite3
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, g
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import random 

# --- Flask & Database Configuration ---
app = Flask(__name__)
DATABASE = 'ml_todo.db'
PRIORITY_LABELS = ['Low', 'Medium', 'High']
task_prioritizer = None 
LAST_TRAINING_ACCURACY = 0.0 # Global variable to store last training performance


# 1. --- Database Helpers ---

def get_db():
    """Opens a new database connection. Requires application context."""
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    """Closes the database connection."""
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    """Initializes the database schema."""
    db = get_db()
    db.execute('''
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            duration_minutes INTEGER,       
            urgency_score INTEGER,          
            importance_score INTEGER,       
            priority TEXT,         
            is_done BOOLEAN NOT NULL DEFAULT 0
        );
    ''')
    db.commit()


# 2. --- Machine Learning Prioritization Component ---

class TaskPrioritizer:
    """Handles training and predicting task priority using Logistic Regression."""
    def __init__(self):
        self.model = None
        self.encoder = LabelEncoder()
        self.encoder.fit(PRIORITY_LABELS) 
        
    def get_feature_data(self, db):
        """Fetches all necessary feature and target data from the database."""
        data = db.execute('''
            SELECT 
                duration_minutes, 
                urgency_score, 
                importance_score, 
                priority 
            FROM tasks 
            WHERE priority IS NOT NULL AND is_done = 0;
        ''').fetchall()
        
        if not data:
            return None, None
            
        X = np.array([[d['duration_minutes'], d['urgency_score'], d['importance_score']] for d in data])
        y_labels = [d['priority'] for d in data]
        y = self.encoder.transform(y_labels)
        
        return X, y

    def train_model_with_history(self):
        """Trains the model and calculates its performance."""
        global LAST_TRAINING_ACCURACY
        
        db = get_db() 
        X_all, y_all = self.get_feature_data(db)
        
        # --- Data Check and Fallback ---
        if X_all is None or len(X_all) < 5:
            print("⚠️ Not enough user feedback. Training with synthetic data.")
            X_all = np.array([
                [30, 1, 1], [120, 1, 2], [10, 5, 5], [45, 3, 3], 
                [240, 5, 4], [60, 2, 4], [15, 4, 2], [90, 3, 5],
                [10, 1, 3], [180, 5, 1], [5, 5, 5], [75, 4, 3],
                [200, 2, 5], [40, 4, 4], [10, 3, 1], [150, 1, 5]
            ])
            y_labels = ['Low', 'Medium', 'High', 'Medium', 
                        'High', 'Medium', 'Low', 'High',
                        'Low', 'Medium', 'High', 'Medium',
                        'High', 'Medium', 'Low', 'High']
            y_all = self.encoder.transform(y_labels)
        
        # --- Model Training ---
        try:
            self.model = LogisticRegression(random_state=42, max_iter=200)
            self.model.fit(X_all, y_all)
            
            # --- Analysis ---
            y_pred = self.model.predict(X_all)
            accuracy = accuracy_score(y_all, y_pred)
            LAST_TRAINING_ACCURACY = round(accuracy * 100, 2)
            
            print(f"✅ ML Model trained successfully. Training Accuracy: {LAST_TRAINING_ACCURACY}%")
        except Exception as e:
             print(f"❌ Error during model training: {e}")
             self.model = None
             LAST_TRAINING_ACCURACY = 0.0 

        return LAST_TRAINING_ACCURACY

    def predict_priority(self, duration, urgency, importance):
        """Predicts the priority level for a new task."""
        if self.model is None:
            return 'Medium' 

        new_data = np.array([[duration, urgency, importance]])
        prediction = self.model.predict(new_data)
        priority_label = self.encoder.inverse_transform(prediction)[0]
        
        return priority_label

# 3. --- Routing Logic ---

@app.route('/')
def index():
    """Main route: Displays the to-do list."""
    db = get_db()
    
    db_tasks = db.execute('''
        SELECT 
            id, title, is_done, priority,
            CASE 
                WHEN priority = 'High' THEN 3
                WHEN priority = 'Medium' THEN 2
                ELSE 1
            END AS priority_sort_key
        FROM tasks
        ORDER BY is_done ASC, priority_sort_key DESC, id DESC;
    ''').fetchall()
    
    tasks = [dict(task) for task in db_tasks]
    
    is_first_task = db.execute('SELECT COUNT(id) FROM tasks').fetchone()[0] == 1
    
    return render_template('index.html', 
                           tasks=tasks, 
                           is_first_task=is_first_task,
                           priority_options=PRIORITY_LABELS,
                           last_accuracy=LAST_TRAINING_ACCURACY)

@app.route('/train')
def train_page():
    """New route for ML Model management and analysis."""
    db = get_db()
    
    # Get the number of tasks available for training
    training_data_count = db.execute('SELECT COUNT(id) FROM tasks WHERE priority IS NOT NULL AND is_done = 0').fetchone()[0]
    
    return render_template('train.html', 
                           current_accuracy=LAST_TRAINING_ACCURACY,
                           data_count=training_data_count)


@app.route('/add', methods=['POST'])
def add_task():
    """Adds a new task and predicts priority."""
    title = request.form['title'].strip()
    
    if not title:
        return redirect(url_for('index'))

    # Simulate Hidden ML Features
    duration = random.randint(5, 240)
    urgency = random.randint(1, 5)
    importance = random.randint(1, 5)

    db = get_db()
    
    # Logic for first task vs. subsequent tasks
    if db.execute('SELECT COUNT(id) FROM tasks').fetchone()[0] == 0:
        predicted_priority = 'Medium'
        print(f"**Manual Feedback Required**: First task '{title}' assigned default priority.")
    else:
        predicted_priority = task_prioritizer.predict_priority(duration, urgency, importance)
        print(f"🤖 Task '{title}' ML predicted priority: {predicted_priority}")

    # Database Insertion
    db.execute('''
        INSERT INTO tasks (title, priority, duration_minutes, urgency_score, importance_score)
        VALUES (?, ?, ?, ?, ?)
    ''', (title, predicted_priority, duration, urgency, importance))
    db.commit()
    
    return redirect(url_for('index'))

@app.route('/feedback/<int:task_id>', methods=['POST'])
def provide_feedback(task_id):
    """Updates the task priority based on user feedback."""
    new_priority = request.form['priority'].strip()
    
    if new_priority not in PRIORITY_LABELS:
        return redirect(url_for('index'))
        
    db = get_db()
    db.execute('UPDATE tasks SET priority = ? WHERE id = ?', (new_priority, task_id))
    db.commit()
    print(f"✅ Feedback received for task {task_id}. Priority corrected to: {new_priority}")

    return redirect(url_for('index'))

@app.route('/retrain', methods=['POST'])
def retrain_model():
    """Manually triggers the ML model to retrain using all feedback data."""
    global task_prioritizer
    print("\n--- Manual Retraining Triggered ---")
    
    # Retraining must be inside an application context
    with app.app_context():
        task_prioritizer.train_model_with_history()
        
    # Redirect to the training page to see the results
    return redirect(url_for('train_page'))

@app.route('/complete/<int:task_id>')
def complete_task(task_id):
    """Marks a task as complete/incomplete."""
    db = get_db()
    db.execute('UPDATE tasks SET is_done = NOT is_done WHERE id = ?', (task_id,))
    db.commit()
    return redirect(url_for('index'))

@app.route('/delete/<int:task_id>')
def delete_task(task_id):
    """Deletes a task."""
    db = get_db()
    db.execute('DELETE FROM tasks WHERE id = ?', (task_id,))
    db.commit()
    return redirect(url_for('index'))


# 4. --- Setup and Execution ---

def setup_app():
    """Initializes the database and the ML model within the application context."""
    global task_prioritizer
    with app.app_context():
        init_db() 
        task_prioritizer = TaskPrioritizer()
        # Train immediately on startup (will use synthetic data first)
        task_prioritizer.train_model_with_history()


if __name__ == '__main__':
    setup_app()
    
    print("\n--- Starting Flask App ---")
    print("Go to: http://127.0.0.1:5000/")
    app.run(debug=True)