from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# NSL-KDD CNN-GRU detector
from backend.inference_nsl import AnomalyDetector
# UNSW NB15 CNN-GRU detector
from backend.inference_unsw import UNSWAnomalyDetector, UNSW_FEATURE_COLUMNS
from backend.database.db import Database
from config import config
import threading
import time
import random
from datetime import datetime
import pandas as pd
import numpy as np

#pdf report generation and reportlab libarary 
from flask import send_file
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

#=================================================
# FLASK APPLICATION INITIALIZATION
#=================================================
app = Flask(__name__,
    template_folder='../frontend/templates',
    static_folder='../frontend/static')
app.config.from_object(config['development'])
app.secret_key = app.config['SECRET_KEY']

# Initialize database
db = Database(app.config['DATABASE_PATH'])

ACTIVE_DATASET = "NSL-KDD"
# Available datasets
SUPPORTED_DATASETS = [
    "NSL-KDD",
    "UNSW-NB15"
]
# ============================================================
# LOAD NSL-KDD DATASET
# ============================================================
# Column names for NSL-KDD dataset (41 features + 1 label)
FEATURE_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]
COLUMNS = FEATURE_COLUMNS + ['attack', 'level']

# ATTACK CATEGORY MAPPING
ATTACK_CATEGORIES = {
    # DoS
    "apache2": "DoS",   "back": "DoS",   "land": "DoS",   "mailbomb": "DoS",   "neptune": "DoS",
    "pod": "DoS",   "processtable": "DoS",   "smurf": "DoS",   "teardrop": "DoS",   "udpstorm": "DoS",

    # Probe
    "ipsweep": "Probe",   "mscan": "Probe",   "nmap": "Probe",
    "portsweep": "Probe",   "saint": "Probe",   "satan": "Probe",

    # R2L
    "ftp_write": "R2L",   "guess_passwd": "R2L",   "httptunnel": "R2L",   "imap": "R2L",   "multihop": "R2L",
    "named": "R2L",   "phf": "R2L",   "sendmail": "R2L",   "snmpgetattack": "R2L",   "snmpguess": "R2L",
    "warezmaster": "R2L",   "worm": "R2L",   "xlock": "R2L",   "xsnoop": "R2L",

    # U2R
    "buffer_overflow": "U2R",   "loadmodule": "U2R",   "perl": "U2R",
    "ps": "U2R",   "rootkit": "U2R",   "sqlattack": "U2R",   "xterm": "U2R"
}

CATEGORY_DETAILS = {
    "DoS": {
        "severity": "medium",
        "action": "Review firewall settings and monitor traffic volume."
    },
    "Probe": {
        "severity": "low",
        "action": "Monitor network activity and review connected devices."
    },
    "R2L": {
        "severity": "high",
        "action": "Review login attempts, change passwords, and enable multi-factor authentication."
    },
    "U2R": {
        "severity": "critical",
        "action": "Disconnect affected devices, run a malware scan, and review administrator privileges."
    },
    "Unknown": {
        "severity": "medium",
        "action": "Investigate unusual network activity."
    },
}

def get_attack_details(attack_name):
    attack_key = str(attack_name).lower()
    category = ATTACK_CATEGORIES.get(
        attack_key,
        "Unknown"
    )
    details = CATEGORY_DETAILS.get(
        category,
        CATEGORY_DETAILS["Unknown"]
    )
    return {
        "category": category,
        "severity": details["severity"],
        "action": details["action"]
    }

def load_nsl_kdd_dataset():
    # load dataset NSL-KDD
    test_path = "dataset/KDDTest+.txt" 
    # Check if dataset exists
    if not os.path.exists(test_path):
        print(f"ERROR: Dataset not found at {test_path}")
        return None

    test_data = pd.read_csv(test_path, names=COLUMNS)
    test_data = test_data.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Loaded TEST data for simulation: {len(test_data)} connections")
    print(f"- Normal traffic: {len(test_data[test_data['attack'] == 'normal'])}")
    print(f"- Attack traffic: {len(test_data[test_data['attack'] != 'normal'])}")
    return test_data  

def load_unsw_dataset():
    # Load UNSW-NB15 testing dataset for simulation.
    test_path = "dataset/UNSW_NB15_testing-set.csv"

    if not os.path.exists(test_path):
        print(f"ERROR: UNSW-NB15 dataset not found at {test_path}")
        return None

    test_data = pd.read_csv(test_path)
    test_data = test_data.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Loaded UNSW-NB15 TEST data: {len(test_data)} connections")
    print(f"- Normal traffic: {len(test_data[test_data['label'] == 0])}")
    print(f"- Attack traffic: {len(test_data[test_data['label'] == 1])}")
    return test_data 

# Load dataset once
print("\n" + "="*60)
print(" LOADING DATASETS")
print("="*60)
NSL_KDD_DATA = load_nsl_kdd_dataset()
UNSW_DATA = load_unsw_dataset()
    
# ============================================================
# SIMULASI LIVE TRAFFIC (GUNA CNN-GRU MODEL)
# ============================================================
def simulate_nsl_traffic(stop_event):
    # Simulate live traffic using the NSL-KDD dataset.
    print("\n" + "=" * 60)
    print(" LIVE NETWORK SIMULATION STARTED USING NSL-KDD CNN-GRU")
    print("=" * 60)

    if NSL_KDD_DATA is None:
        print("No NSL-KDD dataset available. Cannot simulate.")
        return

    try:
        detector = AnomalyDetector()
        print("NSL-KDD CNN-GRU loaded successfully.")
    except Exception as e:
        print(f"Error: Cannot load NSL-KDD CNN-GRU model: {e}")
        return

    total_connections = len(NSL_KDD_DATA)
    index = 0

    print(f"Total connections in NSL-KDD test dataset: {total_connections}")
    print("Simulation will loop through dataset continuously...\n")

    while not stop_event.is_set():
        try:
            row = NSL_KDD_DATA.iloc[index % total_connections]
            index += 1
            timestamp = datetime.now().isoformat()

            # 1. Get NSL-KDD features
            features = row[FEATURE_COLUMNS].tolist()

            # 2. CNN-GRU prediction
            prediction_result = detector.predict_single(features)
            is_anomaly = prediction_result['is_anomaly']
            confidence = prediction_result['confidence']
            prediction = prediction_result['prediction']

            # 3. Original attack label for display
            actual_attack_label = row['attack']

            if actual_attack_label != 'normal':
                attack_type = actual_attack_label.replace('.', ' ').title()
            else:
                attack_type = None

            if is_anomaly and attack_type is None:
                attack_type = "Unknown Attack"

            # 4. Traffic values
            src_bytes = row['src_bytes'] if not pd.isna(row['src_bytes']) else 0
            dst_bytes = row['dst_bytes'] if not pd.isna(row['dst_bytes']) else 0
            total_bytes = src_bytes + dst_bytes

            # 5. Protocol
            protocol = row['protocol_type']

            if protocol == 'tcp':
                protocol_name = 'TCP'
            elif protocol == 'udp':
                protocol_name = 'UDP'
            else:
                protocol_name = 'ICMP'

            # 6. Normal vs anomalous traffic
            # one dataset row = one connection
            if is_anomaly:
                normal = 0
                anomalous = 1
            else:
                normal = 1
                anomalous = 0

            # 7. Save traffic log
            traffic_log = {
                'timestamp': timestamp,
                'protocol_type': protocol_name,
                'service': row['service'] if not pd.isna(row['service']) else '-',
                'flag': row['flag'] if 'flag' in row and not pd.isna(row['flag']) else '-',
                'duration': int(row['duration']) if 'duration' in row and not pd.isna(row['duration']) else 0,

                # Database column name is total_packets.
                # In this project, it is used as a connection counter.
                # One NSL-KDD row = one simulated connection.
                'total_packets': 1,
                'total_bytes': total_bytes if total_bytes > 0 else 1000,
                'normal_traffic': normal,
                'anomalous_traffic': anomalous,

                # one connection belongs to one protocol only
                'protocol_tcp': 1 if protocol_name.upper() == 'TCP' else 0,
                'protocol_udp': 1 if protocol_name.upper() == 'UDP' else 0,
                'protocol_icmp': 1 if protocol_name.upper() == 'ICMP' else 0
            }
            db.save_traffic_log(traffic_log)

            # 8. Save alert if anomaly is detected
            if is_anomaly:
                print("DEBUG Attack:", actual_attack_label)

                attack_details = get_attack_details(actual_attack_label)
                alert = {
                    'timestamp': timestamp,
                    'is_anomaly': 1,
                    'confidence': confidence,
                    'attack_type': attack_type,
                    'category': attack_details["category"],
                    'protocol': protocol_name,
                    'severity': attack_details["severity"],
                    'recommended_action': attack_details["action"],
                    'status': 'new'
                }
                db.save_anomaly_alert(alert)

                print(
                    f"NSL ANOMALY DETECTED | "
                    f"Prediction: {prediction} | "
                    f"Attack Type: {attack_type} | "
                    f"Category: {attack_details['category']} | "
                    f"Confidence: {confidence:.4f} | "
                    f"Severity: {attack_details['severity']} | "
                    f"Action: {attack_details['action']}"
                )

            else:
                if index % 20 == 0:
                    print(
                        f"NSL NORMAL | "
                        f"Prediction: {prediction} | "
                        f"Confidence: {confidence:.4f} | "
                        f"Connection: 1"
                    )

            time.sleep(random.uniform(0.5, 1.5))

        except Exception as e:
            print(f"NSL SIMULATION ERROR: {e}")
            time.sleep(2)

def simulate_unsw_traffic(stop_event):
    # Simulate live traffic using the UNSW-NB15 dataset. CNN-GRU is used to predict whether traffic is normal or anomalous.
    print("\n" + "=" * 60)
    print(" LIVE NETWORK SIMULATION STARTED USING UNSW-NB15 CNN-GRU")
    print("=" * 60)

    if UNSW_DATA is None:
        print("No UNSW-NB15 dataset available. Cannot simulate.")
        return

    try:
        detector = UNSWAnomalyDetector()
        print("UNSW-NB15 CNN-GRU loaded successfully.")
    except Exception as e:
        print(f"Error: Cannot load UNSW-NB15 CNN-GRU model: {e}")
        return

    total_connections = len(UNSW_DATA)
    index = 0

    print(f"Total connections in UNSW-NB15 test dataset: {total_connections}")
    print("Simulation will loop through dataset continuously...\n")

    while not stop_event.is_set():
        try:
            row = UNSW_DATA.iloc[index % total_connections]
            index += 1
            timestamp = datetime.now().isoformat()

            # 1. Get UNSW-NB15 features
            features = row[UNSW_FEATURE_COLUMNS].tolist()

            # 2. CNN-GRU prediction
            prediction_result = detector.predict_single(features)
            is_anomaly = prediction_result['is_anomaly']
            confidence = prediction_result['confidence']
            prediction = prediction_result['prediction']

            # 3. Original label for display
            actual_label = int(row['label'])

            if actual_label == 1:
                attack_type = str(row['attack_cat']).strip()
            else:
                attack_type = None

            if is_anomaly and attack_type is None:
                attack_type = "Unknown Attack"

            # 4. Traffic values
            src_bytes = row['sbytes'] if not pd.isna(row['sbytes']) else 0
            dst_bytes = row['dbytes'] if not pd.isna(row['dbytes']) else 0
            total_bytes = src_bytes + dst_bytes

            # 5. Protocol
            protocol = str(row['proto']).lower()

            if protocol == 'tcp':
                protocol_name = 'TCP'
            elif protocol == 'udp':
                protocol_name = 'UDP'
            elif protocol == 'icmp':
                protocol_name = 'ICMP'
            else:
                protocol_name = protocol.upper()

            # 6. Normal vs anomalous traffic
            # one dataset row = one connection
            if is_anomaly:
                normal = 0
                anomalous = 1
            else:
                normal = 1
                anomalous = 0

            # 7. Save traffic log
            traffic_log = {
                'timestamp': timestamp,
                'protocol_type': protocol_name,
                'service': row['service'] if not pd.isna(row['service']) else '-',
                'flag': row['flag'] if 'flag' in row and not pd.isna(row['flag']) else '-',
                'duration': int(row['duration']) if 'duration' in row and not pd.isna(row['duration']) else 0,

                # one dataset row = one connection
                'total_packets': 1,
                'total_bytes': total_bytes if total_bytes > 0 else 1000,
                'normal_traffic': normal,
                'anomalous_traffic': anomalous,

                # one connection belongs to one protocol only
                'protocol_tcp': 1 if protocol_name.upper() == 'TCP' else 0,
                'protocol_udp': 1 if protocol_name.upper() == 'UDP' else 0,
                'protocol_icmp': 1 if protocol_name.upper() == 'ICMP' else 0
            }

            db.save_traffic_log(traffic_log)

            # 8. Save alert if anomaly is detected
            if is_anomaly:
                attack_type_clean = attack_type if attack_type else "Unknown Attack"

                alert = {
                    'timestamp': timestamp,
                    'is_anomaly': 1,
                    'confidence': confidence,
                    'attack_type': attack_type_clean,
                    'category': attack_type_clean,
                    'protocol': protocol_name,
                    'severity': 'medium',
                    'recommended_action': 'Review the detected UNSW-NB15 traffic and investigate unusual network activity.',
                    'status': 'new'
                }

                db.save_anomaly_alert(alert)

                print(
                    f"UNSW ANOMALY DETECTED | "
                    f"Prediction: {prediction} | "
                    f"Attack Type: {attack_type_clean} | "
                    f"Confidence: {confidence:.4f}"
                )

            else:
                if index % 20 == 0:
                    print(
                        f"UNSW NORMAL | "
                        f"Prediction: {prediction} | "
                        f"Confidence: {confidence:.4f} | "
                        f"Connection: 1"
                    )

            time.sleep(random.uniform(0.5, 1.5))

        except Exception as e:
            print(f"UNSW SIMULATION ERROR: {e}")
            time.sleep(2)

def simulate_live_traffic(dataset_name, stop_event):
    # Controller function. It decides which dataset simulation should run.
    if dataset_name == "NSL-KDD":
        simulate_nsl_traffic(stop_event)

    elif dataset_name == "UNSW-NB15":
        simulate_unsw_traffic(stop_event)

    else:
        print(f"Unsupported dataset selected: {dataset_name}")

@app.context_processor
def inject_active_dataset():
    #Make active dataset available in all HTML templates.
    return dict(active_dataset=ACTIVE_DATASET)

# ============================================================
# ROUTES
# ============================================================
@app.before_request
def require_login():
    # to ensure user login first
    allowed_routes = ['login', 'signup', 'static', 'clear_session', 'debug_stats']
    
    # If user is not logged in and trying to access protected route
    if 'user_id' not in session and request.endpoint not in allowed_routes:
        return redirect(url_for('login'))
    
    # If user is logged in and trying to access login/signup, redirect to dashboard
    if 'user_id' in session and request.endpoint in ['login', 'signup']:
        return redirect(url_for('dashboard'))

@app.route('/clear-session')
def clear_session():
    # clear all session data (logout paksa)
    session.clear()
    flash('Session cleared. Please login again.', 'info')
    return redirect(url_for('login'))

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')        
        user = db.get_user_by_username(username)
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('signup.html')
        
        existing_user = db.get_user_by_username(username)
        if existing_user:
            flash('Username already exists', 'error')
            return render_template('signup.html')
        
        hashed_password = generate_password_hash(password)
        user_id = db.create_user(username, email, hashed_password)
        
        if user_id:
            session['user_id'] = user_id
            session['username'] = username
            flash('Account created successfully!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Error creating account', 'error')
    
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    stats = db.get_dashboard_stats()
    recent_alerts = db.get_recent_alerts(limit=7)
    attack_dist = db.get_attack_distribution()
    top_attacks = sorted(attack_dist, key=lambda x: x['count'], reverse=True)[:5]
    
    return render_template('dashboard.html',
        username=session['username'],
        stats=stats,
        recent_alerts=recent_alerts,
        attack_dist=attack_dist,
        top_attacks=top_attacks)

@app.route('/change-dataset', methods=['POST'])
def change_dataset():
    # Change active dataset globally.This affects the whole system simulation.
    global ACTIVE_DATASET
    global simulation_thread
    global stop_simulation_event
    selected_dataset = request.form.get('dataset')

    #validate selected dataset
    if selected_dataset not in SUPPORTED_DATASETS:
        flash("Invalid dataset selected.", "error")
        return redirect(url_for('dashboard'))

    #if same dataset, no need restart
    if selected_dataset == ACTIVE_DATASET:
        flash(f"{selected_dataset} is already active.", "info")
        return redirect(url_for('dashboard'))

    #stop current simulation
    stop_simulation_event.set()
    time.sleep(1)

    #update active dataset
    ACTIVE_DATASET = selected_dataset

    #create new stop event for new simulation
    stop_simulation_event = threading.Event()

    #start new simulation using selected dataset
    simulation_thread = threading.Thread(
        target=simulate_live_traffic,
        args=(ACTIVE_DATASET, stop_simulation_event),
        daemon=True
    )
    simulation_thread.start()

    flash(f"Dataset changed to {ACTIVE_DATASET}.", "success")
    return redirect(url_for('dashboard'))

@app.route('/traffic-statistics')
def traffic_statistics():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    traffic_data = db.get_traffic_statistics()
    time_series = db.get_time_series_data()

    if not traffic_data:
        traffic_data = []
    if not time_series:
        time_series = []
    
    return render_template('traffic_stats.html',
        traffic_data=traffic_data,
        time_series=time_series)

@app.route('/anomaly-alerts')
def anomaly_alerts():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 100, type=int)
    alerts, total = db.get_alerts_paginated(page, per_page)
    
    return render_template('anomaly_alerts.html',
        alerts=alerts,
        page=page,
        per_page=per_page,
        total_pages=(total + per_page - 1) // per_page if total > 0 else 1)

@app.route('/historical-reports')
def historical_reports():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    daily_summary = db.get_daily_summary()
    weekly_history = db.get_weekly_detection_history()

    return render_template(
        'historical_reports.html',
        daily_summary=daily_summary,
        weekly_history=weekly_history
    )

# GENERATED SOHO FRIENDLY PDF REPORT
@app.route('/download-report')
def download_report():
    # check user login
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    #create pdf in memory 
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    #get data from database
    stats = db.get_dashboard_stats()
    alerts = db.get_recent_alerts(limit=10)

    #report title
    elements.append(Paragraph("Network Security Report", styles['Title']))
    elements.append(Paragraph(
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles['Normal']
    ))
    elements.append(Spacer(1,12))

    #simple explanation for SOHO users
    elements.append(Paragraph("Report Purpose", styles['Heading2']))
    elements.append(Paragraph(
        "This report provides a simple overview of the network security condition. "
        "If the incident is marked as High or Critical and the user is unsure how to solve it, "
        "this report can be shared with an IT or cybersecurity service provider.",
        styles['Normal']
    ))
    elements.append(Spacer(1,12))

    #security overview
    elements.append(Paragraph("Security Overview", styles['Heading2']))
    overview_data = [
        ["Total Connections", stats["total_connections"]],
        ["Normal Traffic", stats["normal_traffic"]],
        ["Anomalies Detected", stats["total_anomalies"]],
        ["Security Score", f"{stats['security_score']}%"],
    ]

    overview_table = Table(overview_data, colWidths = [180,250])
    overview_table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('BACKGROUND', (0,0), (0,-1), colors.lightgrey),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    elements.append(overview_table)
    elements.append(Spacer(1,12))

    #recent alerts
    elements.append(Paragraph("Detected Security Alerts", styles['Heading2']))
    alert_data = [["Time", "Attack", "Category", "Severity", "Confidence"]]

    for alert in alerts:
        alert_data.append([
            str(alert.get("timestamp", "-"))[:16],
            alert.get("attack_type", "Unknown"),
            alert.get("category", "Unknown"),
            str(alert.get("severity", "medium")).upper(),
            f"{float(alert.get('confidence', 0)) * 100:.1f}%"
        ])

    alert_table = Table(alert_data, colWidths=[85, 80, 70, 70, 70])
    alert_table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(alert_table)
    elements.append(Spacer(1, 12))

    #recommended actions
    elements.append(Paragraph("Recommended Actions", styles['Heading2']))
    action_data = [["Attack", "Severity", "Recommended Action"]]

    for alert in alerts:
        action_data.append([
            alert.get("attack_type", "Unknown"),
            str(alert.get("severity", "medium")).upper(),
            Paragraph(
                alert.get("recommended_action", "Monitor network activity."),
                styles['Normal']
            )
        ])

    action_table = Table(action_data, colWidths=[80, 70, 280])
    action_table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(action_table)
    elements.append(Spacer(1, 12))

    #technical note for security company
    elements.append(Paragraph("Technical Note for IT/Security Provider", styles['Heading2']))
    elements.append(Paragraph(
        "This report was generated from a CNN-GRU anomaly detection system using simulated NSL-KDD network traffic. "
        "The report includes the detected attack type, attack category, severity level, confidence score, "
        "and recommended action to support further investigation.",
        styles['Normal']
    ))

    #build pdf
    doc.build(elements)
    buffer.seek(0)

    #download file
    return send_file(
        buffer,
        as_attachment=True,
        download_name="soho_network_security_report.pdf",
        mimetype="application/pdf"
    )

@app.route('/resolve-alert/<int:alert_id>', methods=['POST'])
def resolve_alert(alert_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))

    db.update_alert_status(alert_id, 'Resolved')
    return redirect(url_for('anomaly_alerts'))

#temporary to fix databse viewer issue
@app.route('/fix-database')
def fix_database():
    conn = db.get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM traffic_logs")
    cursor.execute("DELETE FROM anomaly_alerts")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='traffic_logs'")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='anomaly_alerts'")
    conn.commit()
    conn.close()

    return "Database reset successfully. Go back to the dashboard."

# ni pun temporary
@app.route('/check-traffic-logs')
def check_traffic_logs():
    conn = db.get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM traffic_logs
        ORDER BY id DESC
        LIMIT 10
    """)

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()

    return jsonify(rows)

#=================================================
# API ROUTES
#=================================================
@app.route('/api/traffic-stats')
def api_traffic_stats():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    stats = db.get_traffic_statistics_api()
    return jsonify(stats)

@app.route('/api/attack-types')
def api_attack_types():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    attack_types = db.get_attack_type_distribution()
    return jsonify(attack_types)

@app.route('/api/recent-alerts')
def api_recent_alerts():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    alerts = db.get_recent_alerts(limit=10)
    return jsonify(alerts)

@app.route('/api/debug-stats')
def debug_stats():
    stats = db.get_dashboard_stats()
    return jsonify(stats)

@app.route('/api/traffic-summary')
def api_traffic_summary():
    """API endpoint for traffic summary cards"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    data = db.get_traffic_summary()
    return jsonify(data)

@app.route('/api/recent-connections')
def api_recent_connections():
    """API endpoint for recent connections table"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    conn = db.get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT timestamp, protocol_type, service, flag, duration,
                   total_packets, normal_traffic, anomalous_traffic
        FROM traffic_logs 
        ORDER BY timestamp DESC 
        LIMIT 100
    ''')
    data = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(data)

# ============================================================
# SYSTEM STARTUP
# ============================================================
if __name__ == '__main__':
    # Check if dataset exists
    if not os.path.exists("dataset/KDDTest+.txt"):
        print("\n" + "=" * 60)
        print("ERROR: NSL-KDD Test Dataset not found!")
        print("=" * 60)
        print("\nPlease place the dataset file here:")
        print("D:/Project/dataset/KDDTest+.txt")
        print("=" * 60)
        
        # Ask user to continue anyway?
        response = input("\nContinue with limited functionality? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    #=================================================
    # DATABASE INITIALIZATION
    #=================================================
    db_path = app.config['DATABASE_PATH']
    if not os.path.exists(db_path):
        print(" Creating fresh database...")
        db.init_database()
    else:
        print(" Database already exists. Using existing data.")

    #=================================================
    # DATASET CONFIGURATION
    #=================================================
    # dataset selection
    SUPPORTED_DATASETS = [
        "NSL-KDD",
        "UNSW-NB15"
    ]
    # Used to stop and restart simulation when dataset changes
    simulation_thread = None
    stop_simulation_event = threading.Event()
    
    #=================================================
    # Start simulation thread (only if dataset exists)
    #=================================================
    if NSL_KDD_DATA is not None:
        simulation_thread = threading.Thread(target=simulate_live_traffic, args=(ACTIVE_DATASET, stop_simulation_event), daemon=True)
        simulation_thread.start()
    else:
        print("\n Simulation not started - No dataset available")
    
    print("\n" + "="*60)
    print(" NETWORK ANOMALY DETECTION SYSTEM")
    print("="*60)
    print(" Default login: Create new account via Sign Up")
    print("="*60)
     
    app.run(debug=True, use_reloader=False, host='127.0.0.1', port=5000)
