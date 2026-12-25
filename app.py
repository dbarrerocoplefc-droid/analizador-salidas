import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import tempfile
import os

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_trunk_angle(shoulder, hip):
    dx = hip[0] - shoulder[0]
    dy = hip[1] - shoulder[1]
    radians = np.arctan2(dy, dx)
    angle = np.abs(radians * 180.0 / np.pi)
    return angle

st.title("🏃‍♂️ Sprint Biomechanical Analyzer Pro")
st.write("Análisis completo de velocidad, ángulos articulares, tiempos de contacto/vuelo, gráficos temporales y descarga de datos.")

uploaded_file = st.file_uploader("Elige un archivo de vídeo (MP4/MOV)", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    st.video(video_path)
    
    st.sidebar.header("⚙️ Configuración y Calibración")
    known_length_m = st.sidebar.number_input("Longitud de referencia (m, ej. tacos = 0.7m):", min_value=0.1, value=0.7, step=0.1)
    ref_x1 = st.sidebar.number_input("Referencia X1 (px):", value=100)
    ref_y1 = st.sidebar.number_input("Referencia Y1 (px):", value=500)
    ref_x2 = st.sidebar.number_input("Referencia X2 (px):", value=300)
    ref_y2 = st.sidebar.number_input("Referencia Y2 (px):", value=500)
    ground_y_threshold = st.sidebar.number_input("Altura estimada del suelo (Y en px):", value=650)
    
    if st.button("Ejecutar Análisis Completo"):
        with st.spinner("Procesando fotogramas y extrayendo métricas..."):
            pixel_distance = np.sqrt((ref_x2 - ref_x1)**2 + (ref_y2 - ref_y1)**2)
            if pixel_distance == 0:
                pixel_distance = 1.0
            pixels_per_meter = pixel_distance / known_length_m
            
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)
            
            prev_hip_x = None
            is_grounded = True
            contact_frames = 0
            flight_frames = 0
            last_contact_ms = 0.0
            last_flight_ms = 0.0
            
            time_list = []
            velocity_list = []
            knee_angle_list = []
            trunk_angle_list = []
            
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                current_time = frame_idx / fps
                
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                velocity_ms = 0.0
                knee_angle = 0.0
                trunk_angle = 0.0
                
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    
                    hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x * width,
                           landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y * height]
                    knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x * width,
                            landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y * height]
                    ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x * width,
                             landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y * height]
                    shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * width,
                                landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * height]
                    
                    knee_angle = calculate_angle(hip, knee, ankle)
                    trunk_angle = calculate_trunk_angle(shoulder, hip)
                    
                    if prev_hip_x is not None:
                        delta_pixels = hip[0] - prev_hip_x
                        delta_meters = delta_pixels / pixels_per_meter
                        velocity_ms = max(0.0, delta_meters * fps)
                    prev_hip_x = hip[0]
                    
                    frame_duration_ms = (1.0 / fps) * 1000.0
                    if ankle[1] >= ground_y_threshold - 20:
                        if not is_grounded:
                            is_grounded = True
                            last_flight_ms = flight_frames * frame_duration_ms
                            flight_frames = 0
                        contact_frames += 1
                    else:
                        if is_grounded:
                            is_grounded = False
                            last_contact_ms = contact_frames * frame_duration_ms
                            contact_frames = 0
                        flight_frames += 1
                    
                    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    
                    cv2.putText(image, f"Velocidad: {velocity_ms:.2f} m/s", (40, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(image, f"Rodilla: {int(knee_angle)} deg | Tronco: {int(trunk_angle)} deg", (40, 75), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                
                time_list.append(current_time)
                velocity_list.append(velocity_ms)
                knee_angle_list.append(knee_angle)
                trunk_angle_list.append(trunk_angle)
                
                out.write(image)
            
            cap.release()
            out.release()
            
            st.success("¡Análisis completado con éxito!")
            st.video(output_path)
            
            st.subheader("📊 Evolución Temporal de Métricas Biomecánicas")
            
            df_results = pd.DataFrame({
                'Tiempo (s)': time_list,
                'Velocidad (m/s)': velocity_list,
                'Ángulo Rodilla (°)': knee_angle_list,
                'Ángulo Tronco (°)': trunk_angle_list
            })
            
            st.markdown("### Velocidad Instantánea (m/s)")
            st.line_chart(df_results.set_index('Tiempo (s)')[['Velocidad (m/s)']])
            
            st.markdown("### Ángulos Articulares y del Tronco (°)")
            st.line_chart(df_results.set_index('Tiempo (s)')[['Ángulo Rodilla (°)', 'Ángulo Tronco (°)']])
            
            csv_data = df_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Descargar datos biomecánicos (CSV)",
                data=csv_data,
                file_name="sprint_biomechanics_data.csv",
                mime="text/css" # o text/csv
            )
