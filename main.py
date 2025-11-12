import os
import cv2
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
import streamlit as st
import time

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_CSV = "attendance.csv"

# Ensure folders exist and create attendance CSV with proper headers if needed
def initialize_system():
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    # Create attendance CSV with proper headers if it doesn't exist or is empty
    if not os.path.exists(ATTENDANCE_CSV) or os.path.getsize(ATTENDANCE_CSV) == 0:
        df = pd.DataFrame(columns=["Name", "Time", "Status"])
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"Created new attendance file: {ATTENDANCE_CSV}")

# Load known faces
def load_known_faces():
    known_encodings = []
    known_names = []

    # Check if directory exists
    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"Warning: Known faces directory '{KNOWN_FACES_DIR}' does not exist.")
        return known_encodings, known_names

    # Loop through directories (each person)
    for name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        if os.path.isdir(person_dir):
            # Loop through images in person's directory
            for file in os.listdir(person_dir):
                image_path = os.path.join(person_dir, file)
                try:
                    # Load and ensure proper image format
                    image = cv2.imread(image_path)
                    if image is None:
                        print(f"Failed to load {image_path}")
                        continue
                    
                    # Convert to RGB (face_recognition expects RGB)
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Get face encodings
                    encodings = face_recognition.face_encodings(rgb_image)
                    if encodings:
                        known_encodings.append(encodings[0])
                        known_names.append(name)
                except Exception as e:
                    print(f"Error processing {image_path}: {e}")
    
    print(f"Loaded {len(known_encodings)} faces for {len(set(known_names))} people")
    return known_encodings, known_names

# Save face image
def save_face_image(name, face_image, index=None, gear_status="unknown"):
    person_folder = os.path.join(KNOWN_FACES_DIR, name)
    os.makedirs(person_folder, exist_ok=True)
    
    if index is not None:
        file_path = os.path.join(person_folder, f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{gear_status}_{index}.jpg")
    else:
        file_path = os.path.join(person_folder, f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{gear_status}.jpg")
        
    cv2.imwrite(file_path, face_image)
    print(f"Saved face image for {name} at {file_path}")
    return file_path

# Get current status of a person
def get_current_status(name):
    try:
        if not os.path.exists(ATTENDANCE_CSV) or os.path.getsize(ATTENDANCE_CSV) == 0:
            return "OUT"  # Default status if no record exists
            
        df = pd.read_csv(ATTENDANCE_CSV)
        if "Name" not in df.columns or "Status" not in df.columns:
            return "OUT"  # Default if columns don't exist
            
        last_entries = df[df["Name"] == name]
        if last_entries.empty:
            return "OUT"  # No previous records
        else:
            return last_entries.iloc[-1]["Status"]
    except Exception as e:
        print(f"Error checking status: {e}")
        return "OUT"  # Default to OUT in case of error

# Mark attendance with specific status
def mark_attendance(name, status=None):
    try:
        # Make sure the file exists with proper headers
        if not os.path.exists(ATTENDANCE_CSV) or os.path.getsize(ATTENDANCE_CSV) == 0:
            df = pd.DataFrame(columns=["Name", "Time", "Status"])
            df.to_csv(ATTENDANCE_CSV, index=False)
        
        # Read the CSV file
        df = pd.read_csv(ATTENDANCE_CSV)
        
        # Check if the dataframe has required columns
        if not all(col in df.columns for col in ["Name", "Time", "Status"]):
            df = pd.DataFrame(columns=["Name", "Time", "Status"])
        
        # Add the new attendance record
        now = datetime.now()
        time_str = now.strftime("%Y-%m-%d %H:%M:%S")

        # If status is not provided, determine based on last entry
        if status is None:
            current_status = get_current_status(name)
            status = "IN" if current_status == "OUT" else "OUT"

        # Add new record and save
        new_row = pd.DataFrame({"Name": [name], "Time": [time_str], "Status": [status]})
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)
        
        print(f"Marked {name} as {status} at {time_str}")
        return status, time_str
    
    except Exception as e:
        print(f"Error marking attendance: {e}")
        # If there's an error, create a new CSV and try again
        df = pd.DataFrame(columns=["Name", "Time", "Status"])
        df.to_csv(ATTENDANCE_CSV, index=False)
        
        # Add the record to the new file
        now = datetime.now()
        time_str = now.strftime("%Y-%m-%d %H:%M:%S")
        
        # Default to provided status or IN
        if status is None:
            status = "IN"
        
        new_row = pd.DataFrame({"Name": [name], "Time": [time_str], "Status": [status]})
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)
        
        return status, time_str

# Enrollment Function with Two-Phase Capture (with and without headgear)
def enroll_user():
    name = st.text_input("Enter worker's name")
    num_photos_per_phase = st.number_input("Number of photos to capture per phase", min_value=1, max_value=15, value=5)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("### Phase 1: Without Safety Gear")
        st.write("Capture face images without any caps or safety gear")
    with col2:
        st.write("### Phase 2: With Safety Gear")
        st.write("Capture face images while wearing work caps or safety gear")
    
    if name and st.button("Start Two-Phase Enrollment"):
        status_text = st.empty()
        progress_bar = st.empty()
        progress = progress_bar.progress(0)
        
        # Phase 1: Without headgear
        status_text.info("Phase 1: Please REMOVE any caps or safety headgear")
        time.sleep(2)  # Wait for user to read instructions
        
        phase1_success = capture_faces_for_phase(name, "without_gear", num_photos_per_phase, status_text, progress, 0.0, 0.5)
        
        if phase1_success:
            # Phase 2: With headgear
            status_text.info("Phase 2: Now please PUT ON your work cap or safety headgear")
            time.sleep(3)  # Give time to put on headgear
            
            phase2_success = capture_faces_for_phase(name, "with_gear", num_photos_per_phase, status_text, progress, 0.5, 1.0)
            
            if phase2_success:
                status_text.success(f"Enrollment complete! Captured {num_photos_per_phase*2} total photos for {name}")
            else:
                status_text.warning(f"Phase 2 incomplete. Please try enrollment again.")
        else:
            status_text.error("Phase 1 failed. Please ensure proper lighting and face position.")

# Helper function to capture faces for each phase
def capture_faces_for_phase(name, phase_name, num_photos, status_text, progress_bar, progress_start, progress_end):
    try:
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            status_text.error("Could not open webcam. Please check your camera connection.")
            return False
            
        status_text.info(f"Capturing {num_photos} photos for phase: {phase_name.replace('_', ' ')}. Please look at the camera.")
        
        # Initialize counter and successful captures
        captured_count = 0
        
        # Wait a bit before starting captures to allow user to get ready
        time.sleep(2)
        
        # We'll capture photos at intervals
        last_capture_time = time.time()
        capture_interval = 1  # 1 second between captures
        
        while captured_count < num_photos:
            ret, frame = cap.read()
            if not ret:
                status_text.error("Failed to get frame from camera")
                break
            
            # Always keep in BGR for OpenCV operations
            display_frame = frame.copy()
            
            # Convert to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Explicitly ensure image is uint8 and continuous in memory
            rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
            
            try:
                # Detect faces
                face_locations = face_recognition.face_locations(rgb_frame)
                
                # Draw rectangles around faces
                for top, right, bottom, left in face_locations:
                    cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    
                    # Add progress counter
                    cv2.putText(display_frame, 
                                f"Phase: {phase_name.replace('_', ' ')} ({captured_count}/{num_photos})", 
                                (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow("Enrollment - Two-Phase Capture", display_frame)
                cv2.waitKey(1)
                
                current_time = time.time()
                
                # Capture face if interval has passed and face is detected
                if current_time - last_capture_time >= capture_interval and face_locations:
                    top, right, bottom, left = face_locations[0]
                    
                    # Make the face extraction area larger to include headgear
                    # This is important especially for the "with_gear" phase
                    top = max(0, top - 50)  # Extend upward to include headgear
                    left = max(0, left - 20)  # Add some margin on left
                    right = min(frame.shape[1], right + 20)  # Add some margin on right
                    
                    # Extract face in BGR format (for saving)
                    face_img = frame[top:bottom, left:right]
                    saved_path = save_face_image(name, face_img, captured_count + 1, phase_name)
                    
                    # Update counters and progress
                    captured_count += 1
                    progress_value = progress_start + ((captured_count / num_photos) * (progress_end - progress_start))
                    progress_bar.progress(progress_value)
                    status_text.info(f"Phase: {phase_name.replace('_', ' ')} - Captured photo {captured_count}/{num_photos}")
                    
                    # Update last capture time
                    last_capture_time = current_time
                
            except Exception as e:
                status_text.error(f"Error in face detection: {str(e)}")
                print(f"Detailed error: {e}")
                continue
    
        # Phase completed
        if captured_count == num_photos:
            status_text.success(f"Successfully completed phase: {phase_name.replace('_', ' ')}")
            if 'cap' in locals() and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()
            return True
        else:
            status_text.warning(f"Captured only {captured_count}/{num_photos} photos in {phase_name.replace('_', ' ')} phase.")
            if 'cap' in locals() and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()
            return False
            
    except Exception as e:
        status_text.error(f"Camera error: {str(e)}")
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        return False

# Function to test recognition accuracy with different models/thresholds  
def test_recognition_accuracy():
    st.header("Recognition Accuracy Testing")
    st.write("This tool helps you test the recognition accuracy with different settings")
    
    # Initialize system and load known faces
    initialize_system()
    known_encodings, known_names = load_known_faces()
    
    if not known_encodings:
        st.error("No faces enrolled. Please enroll at least one face first.")
        return
    
    # Set different detection models
    detection_model = st.selectbox("Face Detection Model", 
                                  ["hog", "cnn"],
                                  index=0,
                                  help="HOG is faster but less accurate. CNN is more accurate but requires GPU for good performance.")
    
    # Set different tolerance thresholds  
    tolerance = st.slider("Recognition Tolerance", 0.4, 0.8, 0.6, 0.05,
                         help="Lower values are more strict (fewer false positives). Higher values are more lenient (fewer false negatives).")
    
    if st.button("Start Testing"):
        status_text = st.empty()
        results_area = st.empty()
        
        status_text.info("Starting camera for recognition testing...")
        
        try:
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("Could not open webcam")
                return
                
            status_text.info(f"Testing with model={detection_model}, tolerance={tolerance}. Press 'q' to stop testing.")
            
            # Setup counters for analytics
            total_frames = 0
            faces_detected = 0
            recognized_frames = 0
            unknown_frames = 0
            
            # Dict to track recognition history
            recognition_history = {}
            
            # Start time
            start_time = time.time()
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to get frame from camera")
                    break
                    
                total_frames += 1
                
                # Keep original frame in BGR for display
                display_frame = frame.copy()
                
                # Convert to RGB for face_recognition
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Ensure image is uint8 and continuous
                rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
                
                try:
                    # Get face locations using the selected model
                    face_locations = face_recognition.face_locations(rgb_frame, model=detection_model)
                    
                    if face_locations:
                        faces_detected += 1
                        # Get face encodings
                        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                        
                        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                            # Try to match with known faces using the selected tolerance
                            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=tolerance)
                            name = "Unknown"
                            confidence = 0.0
                            color = (0, 0, 255)  # Red for unknown
                            
                            if True in matches:
                                # Get best match and calculate confidence
                                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                                best_match_index = np.argmin(face_distances)
                                confidence = 1 - face_distances[best_match_index]
                                
                                if matches[best_match_index]:
                                    name = known_names[best_match_index]
                                    recognized_frames += 1
                                    color = (0, 255, 0)  # Green for known
                                    
                                    # Track recognition
                                    if name not in recognition_history:
                                        recognition_history[name] = {"count": 1, "confidence": [confidence]}
                                    else:
                                        recognition_history[name]["count"] += 1
                                        recognition_history[name]["confidence"].append(confidence)
                            else:
                                unknown_frames += 1
                            
                            # Draw rectangle and name with confidence
                            cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                            confidence_text = f"{confidence:.2f}" if confidence > 0 else "N/A"
                            label = f"{name} ({confidence_text})"
                            y = top - 10 if top - 10 > 10 else top + 10
                            cv2.putText(display_frame, label, (left, y), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                except Exception as e:
                    print(f"Recognition error: {e}")
                    continue
                    
                # Add testing parameters as overlay
                cv2.putText(display_frame, f"Model: {detection_model}, Tolerance: {tolerance}", 
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display the frame
                cv2.imshow("Recognition Testing - Press 'q' to stop", display_frame)
                
                # Update the results every 30 frames
                if total_frames % 30 == 0:
                    elapsed_time = time.time() - start_time
                    results = {
                        "Total Frames": total_frames,
                        "Faces Detected": faces_detected,
                        "Recognition Rate": f"{recognized_frames/max(faces_detected, 1)*100:.1f}%" if faces_detected > 0 else "N/A",
                        "Unknown Rate": f"{unknown_frames/max(faces_detected, 1)*100:.1f}%" if faces_detected > 0 else "N/A",
                        "FPS": f"{total_frames/elapsed_time:.1f}",
                        "Recognition History": recognition_history
                    }
                    
                    # Format the results for display
                    result_text = "### Recognition Test Results:\n\n"
                    result_text += f"- **Total Frames**: {results['Total Frames']}\n"
                    result_text += f"- **Faces Detected**: {results['Faces Detected']}\n"
                    result_text += f"- **Recognition Rate**: {results['Recognition Rate']}\n"
                    result_text += f"- **Unknown Rate**: {results['Unknown Rate']}\n"
                    result_text += f"- **FPS**: {results['FPS']}\n\n"
                    
                    result_text += "### Person Recognition Frequency:\n\n"
                    for person, stats in recognition_history.items():
                        avg_confidence = sum(stats["confidence"]) / len(stats["confidence"])
                        result_text += f"- **{person}**: {stats['count']} times (avg conf: {avg_confidence:.2f})\n"
                    
                    results_area.markdown(result_text)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except Exception as e:
            st.error(f"Camera error: {str(e)}")
            
        finally:
            # Clean up
            if 'cap' in locals() and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()
            status_text.success("Recognition testing stopped")
            
            # Display final results if not already done
            if 'results' in locals():
                result_text = "### Final Recognition Test Results:\n\n"
                result_text += f"- **Total Frames**: {results['Total Frames']}\n"
                result_text += f"- **Faces Detected**: {results['Faces Detected']}\n"  
                result_text += f"- **Recognition Rate**: {results['Recognition Rate']}\n"
                result_text += f"- **Unknown Rate**: {results['Unknown Rate']}\n"
                result_text += f"- **FPS**: {results['FPS']}\n\n"
                
                result_text += "### Person Recognition Frequency:\n\n"
                for person, stats in recognition_history.items():
                    avg_confidence = sum(stats["confidence"]) / len(stats["confidence"])
                    result_text += f"- **{person}**: {stats['count']} times (avg conf: {avg_confidence:.2f})\n"
                
                results_area.markdown(result_text)

# Recognition Function for Check-In or Check-Out
def recognize_for_attendance(mode="auto"):
    """
    Recognize faces for attendance with specific mode
    mode: "in" for check-in only, "out" for check-out only, "auto" for automatic toggle
    """
    # Initialize system before loading faces
    initialize_system()
    
    known_encodings, known_names = load_known_faces()
    
    if not known_encodings:
        st.error("No faces enrolled. Please enroll at least one face first.")
        return
        
    status_text = st.empty()
    recognized_text = st.empty()
    status_text.info("Starting camera...")
    
    # Settings for recognition
    model = "hog"  # Default to HOG for speed
    tolerance = 0.6  # Default tolerance
    
    # Get settings from expander
    with st.expander("Advanced Recognition Settings"):
        model = st.selectbox("Face Detection Model", ["hog", "cnn"], index=0)
        tolerance = st.slider("Recognition Tolerance", 0.4, 0.8, 0.6, 0.05)
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Could not open webcam")
            return
            
        status_text.info(f"Recognition started in {mode.upper()} mode. Press 'q' in the webcam window to quit.")
        
        # Dict to track recognized people to avoid duplicate recognition
        recognized_people = {}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to get frame from camera")
                break
                
            # Keep original frame in BGR for display
            display_frame = frame.copy()
            
            # Convert to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Ensure image is uint8 and continuous
            rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
            
            try:
                # Get face locations using selected model
                face_locations = face_recognition.face_locations(rgb_frame, model=model)
                
                if face_locations:
                    # Get face encodings
                    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                    
                    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                        # Try to match with known faces using selected tolerance
                        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=tolerance)
                        name = "Unknown"
                        status = ""
                        confidence = 0.0
                        color = (0, 0, 255)  # Red for unknown
                        
                        if True in matches:
                            # Get best match and calculate confidence
                            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                            best_match_index = np.argmin(face_distances)
                            confidence = 1 - face_distances[best_match_index]
                            
                            if matches[best_match_index]:
                                name = known_names[best_match_index]
                                
                                # Skip if already recognized recently
                                current_time = time.time()
                                if name in recognized_people and current_time - recognized_people[name] < 5:
                                    # Show existing status 
                                    current_status = get_current_status(name)
                                    cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                                    confidence_text = f"{confidence:.2f}"
                                    cv2.putText(display_frame, f"{name} - Already {current_status} ({confidence_text})", 
                                                (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                    continue
                                
                                # Determine status based on mode
                                if mode == "in":
                                    status, time_str = mark_attendance(name, "IN")
                                elif mode == "out":
                                    status, time_str = mark_attendance(name, "OUT")
                                else:  # Auto mode
                                    status, time_str = mark_attendance(name)
                                
                                # Mark as recognized to avoid duplicate processing
                                recognized_people[name] = current_time
                                
                                color = (0, 255, 0)  # Green for known
                                
                                # Show success message in UI
                                recognized_text.success(f"Marked {name} as {status} at {time_str} (Confidence: {confidence:.2f})")
                        
                        # Draw rectangle and name
                        cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                        confidence_text = f"{confidence:.2f}" if confidence > 0 else "N/A"
                        label = f"{name} - {status} ({confidence_text})" if status else f"{name} ({confidence_text})"
                        y = top - 10 if top - 10 > 10 else top + 10
                        cv2.putText(display_frame, label, (left, y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            except Exception as e:
                print(f"Recognition error: {e}")
                continue
                
            # Display the frame
            cv2.imshow("Face Recognition - Press 'q' to quit", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        st.error(f"Camera error: {str(e)}")
        
    finally:
        # Clean up
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        status_text.success("Face recognition stopped")

# View attendance records
def view_attendance():
    try:
        # Make sure the file exists with proper structure
        initialize_system()
        
        # Read and display the attendance records
        if os.path.exists(ATTENDANCE_CSV):
            df = pd.read_csv(ATTENDANCE_CSV)
            
            if not df.empty:
                st.write("All Attendance Records:")
                st.dataframe(df)
                
                # Add filtering options
                st.subheader("Filter Records")
                
                # Date filter
                df['Date'] = pd.to_datetime(df['Time']).dt.date
                unique_dates = sorted(df['Date'].unique())
                
                if len(unique_dates) > 0:
                    selected_date = st.selectbox("Select Date", ["All"] + [str(date) for date in unique_dates])
                
                # Name filter
                unique_names = sorted(df["Name"].unique())
                selected_name = st.selectbox("Select Person", ["All"] + list(unique_names))
                
                # Apply filters
                filtered_df = df.copy()
                
                if selected_date != "All" and 'selected_date' in locals():
                    filtered_df = filtered_df[filtered_df['Date'] == pd.to_datetime(selected_date).date()]
                    
                if selected_name != "All":
                    filtered_df = filtered_df[filtered_df["Name"] == selected_name]
                
                if selected_date != "All" or selected_name != "All":
                    st.write(f"Filtered Records:")
                    st.dataframe(filtered_df)
                    
                    # Show statistics
                    total_in = filtered_df[filtered_df["Status"] == "IN"].shape[0]
                    total_out = filtered_df[filtered_df["Status"] == "OUT"].shape[0]
                    
                    st.write(f"Total Check-ins: {total_in}")
                    st.write(f"Total Check-outs: {total_out}")
                    
                    # Show current status if filtering by name
                    if selected_name != "All" and not filtered_df.empty:
                        current_status = get_current_status(selected_name)
                        if current_status == "IN":
                            st.success(f"{selected_name} is currently CHECKED IN")
                        else:
                            st.info(f"{selected_name} is currently CHECKED OUT")
                
                # Export option
                if st.button("Export to CSV"):
                    export_path = f"attendance_export_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv"
                    if selected_date != "All" or selected_name != "All":
                        filtered_df.to_csv(export_path, index=False)
                    else:
                        df.to_csv(export_path, index=False)
                    st.success(f"Exported to {export_path}")
            else:
                st.info("No attendance records found")
        else:
            st.info("No attendance records found")
    except Exception as e:
        st.error(f"Error viewing attendance: {e}")
        # If there's an error, create a new CSV
        df = pd.DataFrame(columns=["Name", "Time", "Status"])
        df.to_csv(ATTENDANCE_CSV, index=False)
        st.info("Created new attendance file. No records yet.")

# Streamlit UI
def main():
    st.title("👁️ Face Recognition Attendance System")
    
    # Always initialize the system at startup
    initialize_system()
    
    menu = st.sidebar.radio("Choose Action", 
                           ["Enroll Face", "Mark Attendance", "View Attendance"])
    
    if menu == "Enroll Face":
        st.header("Enroll New Face")
        enroll_user()
    
    elif menu == "Mark Attendance":
        st.header("Mark Attendance")
        
        # Add option to choose mode
        mode = st.radio("Select Mode:", 
                        ["Auto (Toggle IN/OUT)", "Check IN Only", "Check OUT Only"])
        
        if st.button("Start Face Recognition"):
            if mode == "Auto (Toggle IN/OUT)":
                recognize_for_attendance("auto")
            elif mode == "Check IN Only":
                recognize_for_attendance("in")
            else:  # Check OUT Only
                recognize_for_attendance("out")
    
    elif menu == "View Attendance":
        st.header("Attendance Records")
        view_attendance()

if __name__ == "__main__":
    main()