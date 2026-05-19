from flask import Flask, render_template, Response, request, redirect, flash, url_for
import cv2
import os
import mysql.connector
import webbrowser
from datetime import datetime, timedelta, date
import logging
import numpy as np
import time
import shutil
import subprocess
import sys

app = Flask(__name__)
app.secret_key = "smart_attendance_secret_key"

# ==================== DATABASE SETUP ====================
try:
    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="project_attendance",
        connection_timeout=300,
        port=3306
    )
    setup_cursor = db.cursor()
    print("✅ Database connected successfully")
    
except mysql.connector.Error as err:
    print(f"❌ Database connection error: {err}")
    exit(1)

# Create tables
setup_cursor.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id BIGINT PRIMARY KEY,
        name VARCHAR(100),
        department VARCHAR(50),
        course VARCHAR(50),
        year INT,
        photo VARCHAR(255),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")
setup_cursor.fetchall()

setup_cursor.execute("""
    CREATE TABLE IF NOT EXISTS attendance_records (
        id INT AUTO_INCREMENT PRIMARY KEY,
        student_id BIGINT,
        date DATE,
        entry_time TIME,
        exit_time TIME,
        status VARCHAR(20),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
    )
""")
setup_cursor.fetchall()
db.commit()
print("✅ Tables created/verified successfully")

setup_cursor.close()

# ==================== FACE RECOGNITION SETUP ====================
os.makedirs("trainer", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_module_available = True
    print("✅ Face recognizer created successfully")
except AttributeError:
    print("❌ ERROR: OpenCV face module not available.")
    print("Run: pip install opencv-contrib-python")
    face_module_available = False
    recognizer = None

# Load trained model
trainer_file = "trainer/trainer.yml"
if face_module_available and os.path.exists(trainer_file):
    try:
        recognizer.read(trainer_file)
        file_size = os.path.getsize(trainer_file)
        print(f"✅ Face recognizer loaded successfully (Size: {file_size} bytes)")
    except Exception as e:
        print(f"❌ Error loading face recognizer: {e}")
        recognizer = cv2.face.LBPHFaceRecognizer_create() if face_module_available else None
else:
    print("⚠️ No trained model found.")

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
print("✅ Face cascade classifier loaded")

# ==================== ADJUSTABLE CONFIDENCE THRESHOLD ====================
# Lower confidence = better match (0 is perfect)
CONFIDENCE_THRESHOLD = 80  # Increased for better tolerance

# ==================== LOGGING ====================
logging.basicConfig(level=logging.INFO)

# ==================== HELPER FUNCTION ====================
def execute_query(query, params=None, fetch_one=False, fetch_all=False, commit=False):
    cursor = None
    try:
        cursor = db.cursor(dictionary=True)
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        
        result = None
        if fetch_one:
            result = cursor.fetchone()
        elif fetch_all:
            result = cursor.fetchall()
        
        if commit:
            db.commit()
        
        return result
    except Exception as e:
        print(f"❌ Database error: {e}")
        if commit:
            db.rollback()
        return None
    finally:
        if cursor:
            cursor.close()

# ==================== TRAINING FUNCTION ====================
def train_model():
    """Run the training script and return success status"""
    try:
        print("🔄 Running training script...")
        
        # Run the training script and capture output
        result = subprocess.run(
            [sys.executable, "train_model.py"], 
            capture_output=True, 
            text=True,
            timeout=120  # Increased timeout
        )
        
        # Print output for debugging
        print("=" * 50)
        print("TRAINING OUTPUT:")
        print("=" * 50)
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("Training stderr:", result.stderr)
        print("=" * 50)
        
        # Check if training was successful
        model_path = "trainer/trainer.yml"
        if result.returncode == 0 and os.path.exists(model_path):
            file_size = os.path.getsize(model_path)
            if file_size > 0:
                print(f"✅ Model trained successfully! Size: {file_size} bytes")
                
                # Reload the recognizer
                global recognizer
                if face_module_available:
                    try:
                        recognizer = cv2.face.LBPHFaceRecognizer_create()
                        recognizer.read(model_path)
                        print("✅ Recognizer reloaded successfully")
                    except Exception as e:
                        print(f"⚠️ Could not reload recognizer: {e}")
                
                return True
            else:
                print("❌ Model file is empty!")
                return False
        else:
            print(f"❌ Training failed with return code: {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Training timed out after 120 seconds")
        return False
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return False

# ==================== ROUTES ====================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/attendance")
def attendance():
    return render_template("attendance.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        try:
            student_id = int(request.form["id"])
            name = request.form["name"]
            department = request.form["department"]
            course = request.form["course"]
            year = int(request.form["year"])
        except (KeyError, ValueError) as e:
            flash(f"Invalid input: {str(e)}")
            return redirect("/register")

        # Check if ID already exists
        existing = execute_query("SELECT id FROM students WHERE id = %s", (student_id,), fetch_one=True)
        if existing:
            flash(f"❌ Error: ID {student_id} already exists.")
            return redirect("/register")

        # Create dataset folder
        folder_name = f"{student_id}_{name}".replace(" ", "_")
        folder = f"dataset/{folder_name}"
        try:
            os.makedirs(folder, exist_ok=True)
            print(f"✅ Created folder: {folder}")
        except Exception as e:
            flash(f"Error creating folder: {str(e)}")
            return redirect("/register")

        # Handle uploaded files
        uploaded_files = request.files.getlist("photos")
        if not uploaded_files or uploaded_files[0].filename == '':
            flash("No files selected.")
            return redirect("/register")

        saved_count = 0
        error_count = 0
        
        for file in uploaded_files:
            if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    file_bytes = np.frombuffer(file.read(), np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    
                    if img is None:
                        error_count += 1
                        continue
                    
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = faceCascade.detectMultiScale(gray, 1.3, 5)
                    
                    if len(faces) == 0:
                        print(f"⚠️ No face detected in {file.filename}")
                        error_count += 1
                        continue
                    
                    for i, (x, y, w, h) in enumerate(faces):
                        face_roi = gray[y:y+h, x:x+w]
                        face_roi = cv2.resize(face_roi, (200, 200))
                        face_roi = cv2.equalizeHist(face_roi)
                        existing_count = len([f for f in os.listdir(folder) if f.endswith(('.jpg', '.jpeg', '.png'))])
                        filename = f"{existing_count + i + 1}.jpg"
                        cv2.imwrite(os.path.join(folder, filename), face_roi)
                        saved_count += 1
                    
                    print(f"✅ Saved {len(faces)} faces from {file.filename}")
                    
                except Exception as e:
                    print(f"❌ Error processing {file.filename}: {e}")
                    error_count += 1
                    continue

        if saved_count == 0:
            flash(f"No valid face images detected. {error_count} files had errors.")
            if len(os.listdir(folder)) == 0:
                os.rmdir(folder)
            return redirect("/register")

        # Insert into database
        success = execute_query(
            "INSERT INTO students (id, name, department, course, year, photo) VALUES (%s, %s, %s, %s, %s, %s)",
            (student_id, name, department, course, year, folder_name),
            commit=True
        )
        
        if success is not False:
            flash(f"✅ {name} registered with {saved_count} face images")
            
            # Run training
            if train_model():
                flash("✅ Model training completed successfully!")
            else:
                flash("⚠️ Training completed but model file not found. Please check console for errors.")
        else:
            flash(f"❌ Error saving to database")
            shutil.rmtree(folder, ignore_errors=True)
            return redirect("/register")

        return redirect("/")

    return render_template("register.html")

# ==================== UPDATE PHOTOS FOR EXISTING STUDENT ====================
@app.route("/update_photos/<int:student_id>", methods=["GET", "POST"])
def update_photos(student_id):
    # Get student info
    student = execute_query(
        "SELECT id, name, photo FROM students WHERE id = %s",
        (student_id,),
        fetch_one=True
    )
    
    if not student:
        flash("Student not found")
        return redirect(url_for('view_students'))
    
    if request.method == "POST":
        folder = f"dataset/{student['photo']}"
        
        # Check if folder exists
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
        
        # Handle uploaded files
        uploaded_files = request.files.getlist("photos")
        if not uploaded_files or uploaded_files[0].filename == '':
            flash("No files selected.")
            return redirect(url_for('update_photos', student_id=student_id))
        
        saved_count = 0
        error_count = 0
        existing_count = len([f for f in os.listdir(folder) if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        for file in uploaded_files:
            if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    file_bytes = np.frombuffer(file.read(), np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    
                    if img is None:
                        error_count += 1
                        continue
                    
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = faceCascade.detectMultiScale(gray, 1.3, 5)
                    
                    if len(faces) == 0:
                        print(f"⚠️ No face detected in {file.filename}")
                        error_count += 1
                        continue
                    
                    for i, (x, y, w, h) in enumerate(faces):
                        face_roi = gray[y:y+h, x:x+w]
                        face_roi = cv2.resize(face_roi, (200, 200))
                        face_roi = cv2.equalizeHist(face_roi)
                        filename = f"{existing_count + saved_count + i + 1}.jpg"
                        cv2.imwrite(os.path.join(folder, filename), face_roi)
                        saved_count += 1
                    
                except Exception as e:
                    print(f"❌ Error processing {file.filename}: {e}")
                    error_count += 1
                    continue
        
        if saved_count > 0:
            flash(f"✅ Added {saved_count} new photos for {student['name']}")
            if error_count > 0:
                flash(f"⚠️ {error_count} files had no detectable faces")
            
            # Retrain model
            if train_model():
                flash("✅ Model retrained successfully!")
            else:
                flash("⚠️ Training completed but model file not found.")
        else:
            flash(f"No valid faces detected. Please upload clear face photos. {error_count} files had errors.")
        
        return redirect(url_for('view_students'))
    
    return render_template("update_photos.html", student=student)

@app.route("/department/<string:dept>/<string:course>/<int:year>")
def department_students(dept, course, year):
    students = execute_query(
        "SELECT id, name, photo FROM students WHERE department = %s AND course = %s AND year = %s ORDER BY name",
        (dept, course, year),
        fetch_all=True
    ) or []
    
    sixty_days_ago = datetime.now().date() - timedelta(days=60)
    
    student_data = []
    for student in students:
        present_count = execute_query(
            "SELECT COUNT(*) as count FROM attendance_records WHERE student_id = %s AND date >= %s",
            (student['id'], sixty_days_ago),
            fetch_one=True
        )
        present_days = present_count['count'] if present_count else 0
        percentage = (present_days / 60) * 100 if present_days > 0 else 0
        
        student_data.append({
            'id': student['id'],
            'name': student['name'],
            'percentage': round(percentage, 2),
            'present_days': present_days
        })
    
    dept_name = f"{dept} - {course} - Year {year}"
    return render_template("department.html", 
                          students=student_data, 
                          department=dept_name,
                          dept=dept,
                          course=course,
                          year=year)

# ==================== VIDEO STREAMING ====================
def generate_frames(mode="entry"):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        logging.error("Cannot open camera")
        error_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_img, "Camera Error", (50, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        ret, buffer = cv2.imencode(".jpg", error_img)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        return

    last_record_time = {}
    student_cache = {}
    frame_count = 0
    
    # Track consecutive detections for each student
    consecutive_detections = {}
    
    while True:
        success, frame = cam.read()
        if not success:
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        cv2.putText(frame, f"MODE: {mode.upper()}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Track which faces were detected this frame
        detected_ids = []
        
        for (x, y, w, h) in faces:
            try:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                
                if recognizer is not None and os.path.exists("trainer/trainer.yml"):
                    try:
                        # Predict the face
                        student_id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                        
                        print(f"🔍 ID: {student_id}, Confidence: {confidence:.2f}")
                        
                        # Show confidence on frame
                        cv2.putText(frame, f"Conf: {confidence:.1f}", (x + w + 5, y + 20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Check if this is a good match
                        if confidence < CONFIDENCE_THRESHOLD:
                            # Get student info
                            student_info = None
                            if student_id in student_cache:
                                student_info = student_cache[student_id]
                            else:
                                result = execute_query(
                                    "SELECT name FROM students WHERE id=%s",
                                    (student_id,),
                                    fetch_one=True
                                )
                                if result:
                                    student_info = result
                                    student_cache[student_id] = student_info
                            
                            if student_info:
                                name = student_info['name']
                                detected_ids.append(student_id)
                                
                                # Update consecutive detection count
                                if student_id not in consecutive_detections:
                                    consecutive_detections[student_id] = 0
                                consecutive_detections[student_id] += 1
                                
                                # Display name
                                cv2.putText(frame, name, (x, y-10),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                
                                # Mark attendance after 3 consecutive detections
                                if consecutive_detections[student_id] >= 3:
                                    now = datetime.now()
                                    today = now.strftime("%Y-%m-%d")
                                    current_time = now.strftime("%H:%M:%S")
                                    
                                    student_key = f"{student_id}_{today}"
                                    
                                    if student_key not in last_record_time or \
                                       (now - last_record_time[student_key]).total_seconds() > 30:
                                        
                                        record = execute_query(
                                            "SELECT * FROM attendance_records WHERE student_id=%s AND date=%s",
                                            (student_id, today),
                                            fetch_one=True
                                        )
                                        
                                        if mode == "entry":
                                            if not record:
                                                execute_query(
                                                    "INSERT INTO attendance_records (student_id, date, entry_time, status) VALUES (%s, %s, %s, 'Present')",
                                                    (student_id, today, current_time),
                                                    commit=True
                                                )
                                                cv2.putText(frame, "✓ ENTRY", (x, y-70),
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                                                print(f"✅ ENTRY: {name}")
                                                last_record_time[student_key] = now
                                                consecutive_detections[student_id] = 0
                                        
                                        elif mode == "exit":
                                            if record and record['exit_time'] is None:
                                                execute_query(
                                                    "UPDATE attendance_records SET exit_time=%s WHERE student_id=%s AND date=%s",
                                                    (current_time, student_id, today),
                                                    commit=True
                                                )
                                                cv2.putText(frame, "✓ EXIT", (x, y-70),
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                                                print(f"✅ EXIT: {name}")
                                                last_record_time[student_key] = now
                                                consecutive_detections[student_id] = 0
                                            elif record and record['exit_time']:
                                                cv2.putText(frame, "EXIT DONE", (x, y-70),
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                                            else:
                                                cv2.putText(frame, "NO ENTRY", (x, y-70),
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                else:
                                    cv2.putText(frame, f"VERIFYING... ({consecutive_detections[student_id]}/3)", (x, y-70),
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                            else:
                                cv2.putText(frame, "NOT IN DB", (x, y-10),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        else:
                            cv2.putText(frame, "UNKNOWN", (x, y-10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    except cv2.error as e:
                        print(f"❌ OpenCV error: {e}")
                
                else:
                    cv2.putText(frame, "MODEL NOT TRAINED", (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

            except Exception as e:
                logging.error(f"Error processing face: {e}")
        
        # Reset consecutive counts for faces not detected this frame
        for student_id in list(consecutive_detections.keys()):
            if student_id not in detected_ids:
                consecutive_detections[student_id] = 0

        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    cam.release()

@app.route("/video/<mode>")
def video(mode):
    if mode not in ["entry", "exit"]:
        return "Invalid mode", 400
    return Response(generate_frames(mode),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/student/<int:student_id>")
def student(student_id):
    student = execute_query(
        "SELECT name, photo, department, course, year FROM students WHERE id=%s",
        (student_id,),
        fetch_one=True
    )
    
    if not student:
        return "Student Not Found", 404

    records = execute_query(
        "SELECT date, entry_time, exit_time, status FROM attendance_records WHERE student_id=%s ORDER BY date DESC",
        (student_id,),
        fetch_all=True
    ) or []
    
    sixty_days_ago = datetime.now().date() - timedelta(days=60)
    filtered_records = [r for r in records if r['date'] >= sixty_days_ago]
    present_days = len(filtered_records)
    percentage = (present_days / 60) * 100 if present_days > 0 else 0

    return render_template("student.html",
                           name=student['name'],
                           photo=student['photo'],
                           department=student['department'],
                           course=student['course'],
                           year=student['year'],
                           percentage=round(percentage, 2),
                           records=filtered_records,
                           present_days=present_days,
                           total_days=60,
                           student_id=student_id)

@app.route("/view")
def view_students():
    students = execute_query(
        "SELECT id, name, department, course, year, created_at FROM students ORDER BY created_at DESC",
        fetch_all=True
    ) or []
    
    return render_template("view.html", students=students)

@app.route("/records")
def view_records():
    sixty_days_ago = datetime.now().date() - timedelta(days=60)
    
    records = execute_query("""
        SELECT ar.id, s.id as student_id, s.name, s.department, s.course, s.year, 
               ar.date, ar.entry_time, ar.exit_time, ar.status, ar.created_at
        FROM attendance_records ar
        JOIN students s ON ar.student_id = s.id
        WHERE ar.date >= %s
        ORDER BY ar.date DESC, ar.entry_time DESC
    """, (sixty_days_ago,), fetch_all=True) or []
    
    return render_template("records.html", records=records)

@app.route("/test_db")
def test_db():
    try:
        students = execute_query("SELECT id, name, created_at FROM students ORDER BY created_at DESC", fetch_all=True) or []
        attendance = execute_query("SELECT COUNT(*) as count FROM attendance_records", fetch_one=True)
        
        result = f"""
        <html>
        <head><title>Database Test</title>
        <style>
            body {{ font-family: Arial; padding: 20px; }}
            .success {{ color: green; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; }}
            th {{ background-color: #4CAF50; color: white; }}
        </style>
        </head>
        <body>
            <h2>Database Status</h2>
            <p class="success">✅ Database connected: project_attendance</p>
            <p>📊 Students: {len(students)}</p>
            <p>📊 Attendance Records: {attendance['count'] if attendance else 0}</p>
            <h3>Students:</h3>
            <table>
                <tr><th>ID</th><th>Name</th><th>Registered</th></tr>
        """
        for s in students:
            result += f"<tr><td>{s['id']}</td><td>{s['name']}</td><td>{s['created_at']}</td></tr>"
        result += "</table><br><a href='/'>Back</a></body></html>"
        return result
    except Exception as e:
        return f"<h2>Error</h2><p>{str(e)}</p>"

@app.route("/delete_student/<int:student_id>", methods=["POST"])
def delete_student(student_id):
    try:
        result = execute_query("SELECT photo FROM students WHERE id = %s", (student_id,), fetch_one=True)
        
        if result:
            folder_name = result['photo']
            execute_query("DELETE FROM students WHERE id = %s", (student_id,), commit=True)
            
            folder_path = f"dataset/{folder_name}"
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
            
            flash(f"✅ Student deleted")
            
            # Retrain model after deletion
            if train_model():
                flash("✅ Model retrained successfully!")
        else:
            flash(f"❌ Student not found")
    except Exception as e:
        flash(f"❌ Error: {str(e)}")
    
    return redirect(url_for('view_students'))

@app.route("/delete_attendance/<int:record_id>", methods=["POST"])
def delete_attendance(record_id):
    try:
        execute_query("DELETE FROM attendance_records WHERE id = %s", (record_id,), commit=True)
        flash("✅ Record deleted")
    except Exception as e:
        flash(f"❌ Error: {str(e)}")
    
    return redirect(url_for('view_records'))

@app.route("/retrain", methods=["POST"])
def retrain():
    """Manual retrain endpoint"""
    if train_model():
        flash("✅ Model retrained successfully!")
    else:
        flash("❌ Training failed. Check console for errors.")
    return redirect(url_for('view_students'))

if __name__ == "__main__":
    print("=" * 50)
    print("🚀 Starting Smart Attendance System")
    print("=" * 50)
    print("\n📌 Test database: http://127.0.0.1:5000/test_db")
    print("📌 Register: http://127.0.0.1:5000/register")
    print("📌 View Students: http://127.0.0.1:5000/view")
    print("📌 Take Attendance: http://127.0.0.1:5000/attendance")
    print("\n💡 Tips for good face recognition:")
    print("   • Upload 10-20 clear photos per student")
    print("   • Include different angles and lighting conditions")
    print("   • Make sure faces are clearly visible")
    print("   • Photos should be well-lit and not blurry")
    print("=" * 50)
    
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(debug=False, host="127.0.0.1", port=5000, threaded=True)