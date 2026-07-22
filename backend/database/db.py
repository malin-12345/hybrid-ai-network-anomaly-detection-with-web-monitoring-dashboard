#database operations for anomaly detection system
import sqlite3 
import json
from datetime import datetime, timedelta
import random
import os

class Database:
    #initialize db connection
    def __init__(self, db_path):
        self.db_path = db_path
        #create directory if it doesnt exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        #initial database (create table)
        self.init_database()

    #open connection ke sqlite 
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        #supaya result boleh access guna nama column 
        conn.row_factory = sqlite3.Row 
        return conn
    
    #initialize db tables
    def init_database(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        #create users table: simpan account login
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        #create anomaly_alerts table: simpan result dari model bukan dataset raw
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS anomaly_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                is_anomaly INTEGER NOT NULL,
                confidence REAL,
                attack_type TEXT,
                category TEXT,
                protocol TEXT,
                severity TEXT DEFAULT 'medium',
                recommended_action TEXT,
                status TEXT DEFAULT 'Active',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        #create traffic_logs table: untuk dashboard graph
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS traffic_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                protocol_type TEXT,
                service TEXT,
                flag TEXT,
                duration INTEGER,
                total_packets INTEGER,
                total_bytes INTEGER,
                normal_traffic INTEGER,
                anomalous_traffic INTEGER,
                protocol_tcp INTEGER,
                protocol_udp INTEGER,
                protocol_icmp INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        #insert sample data for testing if tables are empty
        # sample data disabled because live simulation now uses CNN-GRU predictions
        # self.insert_sample_data(cursor)
        conn.commit()
        conn.close()
            
    def get_user_by_username(self, username):
        #get user by username for authentication
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()
        return user
    
    def create_user(self, username, email, password):
        #create new user account dalam db
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                (username, email, password)
            )
            conn.commit()
            user_id = cursor.lastrowid
            return user_id
        except sqlite3.IntegrityError:
            return None
        finally:
            conn.close()

    def get_dashboard_stats(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        # Dashboard statistics.
        # total_packets is treated as the total number of simulated connections.
        cursor.execute('''
            SELECT
                COALESCE(SUM(total_packets), 0) AS total_connections,
                COALESCE(SUM(normal_traffic), 0) AS normal_traffic,
                COALESCE(SUM(anomalous_traffic), 0) AS total_anomalies
            FROM traffic_logs
        ''')
        row = dict(cursor.fetchone())

        total_connections = row["total_connections"]
        normal_traffic = row["normal_traffic"]
        total_anomalies = row["total_anomalies"]

        security_score = (normal_traffic / total_connections) * 100 if total_connections > 0 else 0
        conn.close()

        return {
            "total_connections": total_connections,
            "normal_traffic": normal_traffic,
            "total_anomalies": total_anomalies,
            "security_score": round(security_score, 2),
            "high_error_rate": 0,
            "failed_logins": 0,
            "connection_spike": 0
        }
    
    def get_attack_distribution(self):
        #get distribution of attack types for dashboard pie chart
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT attack_type, COUNT(*) as count
            FROM anomaly_alerts
            WHERE attack_type IS NOT NULL
            GROUP BY attack_type
        ''')
        data = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return data

    def get_recent_alerts(self, limit=5):
        #get recent anomaly alerts for dashboard table
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM anomaly_alerts
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        alerts = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return alerts
    
    def get_traffic_summary(self):
        #get summary of today's traffic for dashboard summary cards
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT
                COALESCE(SUM(total_packets), 0) as total_packets,
                COALESCE(SUM(normal_traffic), 0) as total_normal,
                COALESCE(SUM(anomalous_traffic), 0) as total_anomalous,
                COALESCE(SUM(protocol_tcp), 0) as total_tcp,
                COALESCE(SUM(protocol_udp), 0) as total_udp,
                COALESCE(SUM(protocol_icmp), 0) as total_icmp
            FROM traffic_logs
            WHERE date(timestamp) = date('now')
        ''')
        summary = dict(cursor.fetchone())
        conn.close()
        return summary
    
    def get_traffic_statistics(self):
        #get hourly traffic statistics for dashboard graph
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT
                strftime('%H:00', timestamp) as hour,
                COALESCE(SUM(total_packets), 0) as packets,
                COALESCE(SUM(normal_traffic), 0) as normal,
                COALESCE(SUM(anomalous_traffic), 0) as anomalous
            FROM traffic_logs
            WHERE date(timestamp) = date('now')
            GROUP BY hour
            ORDER BY hour
        ''')
        stats = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return stats 
    
    #get traffic statistic for API
    def get_traffic_statistics_api(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT
                substr(timestamp, 12, 5) as time,
                COALESCE(SUM(normal_traffic), 0) as normal,
                COALESCE(SUM(anomalous_traffic), 0) as anomalous,
                COALESCE(SUM(normal_traffic + anomalous_traffic), 0) as total
            FROM traffic_logs
            GROUP BY substr(timestamp, 1, 16)
            ORDER BY substr(timestamp, 1, 16) DESC
            LIMIT 20
        ''')

        data = [dict(row) for row in cursor.fetchall()]
        conn.close()

        data.reverse()
        return data
    
    def get_time_series_data(self):
        #get time series for 7 hari lepas
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT
                timestamp,
                total_packets,
                anomalous_traffic
            FROM traffic_logs
            WHERE timestamp >= datetime('now', '-7 days')
            ORDER BY timestamp
        ''')
        data = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return data
    
    def get_alerts_paginated(self, page, per_page):
        offset = (page - 1) * per_page
        conn = self.get_connection()
        cursor = conn.cursor()
    
        # Sort by severity (critical first) then timestamp
        # severity order: critical > high > medium > low
        cursor.execute('''
            SELECT * FROM anomaly_alerts
            ORDER BY
                CASE status
                    WHEN 'Active' THEN 1
                    WHEN 'Resolved' THEN 2
                    ELSE 3
                END,
                CASE severity
                    WHEN 'critical' THEN 1
                    WHEN 'high' THEN 2
                    WHEN 'medium' THEN 3
                    ELSE 4
                END,
                timestamp DESC
            LIMIT ? OFFSET ?
        ''', (per_page, offset))
        alerts = [dict(row) for row in cursor.fetchall()]
    
        cursor.execute('SELECT COUNT(*) as count FROM anomaly_alerts')
        total = cursor.fetchone()['count']
        conn.close()
        return alerts, total
    
    def get_daily_summary(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        today = datetime.now().date().isoformat()

        cursor.execute("""
            SELECT 
                COALESCE(SUM(total_packets), 0) AS total_connections,
                COALESCE(SUM(anomalous_traffic), 0) AS anomalies_detected
            FROM traffic_logs
            WHERE date(timestamp) = ?
        """, (today,))

        traffic = dict(cursor.fetchone())
        conn.close()

        return {
            "date": today,
            "total_connections": traffic["total_connections"],
            "anomalies_detected": traffic["anomalies_detected"],
            "alerts": traffic["anomalies_detected"]
        }
    
    def get_weekly_detection_history(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT 
                date(timestamp) AS report_date,
                COALESCE(SUM(total_packets), 0) AS total_connections,
                COALESCE(SUM(anomalous_traffic), 0) AS anomalies_detected
            FROM traffic_logs
            GROUP BY date(timestamp)
            ORDER BY report_date DESC
        """)

        rows = [dict(row) for row in cursor.fetchall()]
        weekly_history = {}

        for row in rows:
            report_date = row["report_date"]
            date_obj = datetime.strptime(report_date, "%Y-%m-%d")
            week_number = date_obj.isocalendar().week
            week_label = f"Week {week_number}"

            if week_label not in weekly_history:
                weekly_history[week_label] = {
                    "total_connections": 0,
                    "anomalies_detected": 0,
                    "alerts": 0,
                    "days": []
                }

            daily_total = row["total_connections"]
            daily_anomalies = row["anomalies_detected"]
            daily_alerts = row["anomalies_detected"]

            weekly_history[week_label]["total_connections"] += daily_total
            weekly_history[week_label]["anomalies_detected"] += daily_anomalies
            weekly_history[week_label]["alerts"] += daily_alerts

            weekly_history[week_label]["days"].append({
                "date": report_date,
                "total_connections": daily_total,
                "anomalies_detected": daily_anomalies,
                "alerts": daily_alerts
            })

        conn.close()
        return weekly_history

    #save anomaly alert to db
    def save_anomaly_alert(self, alert_data):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO anomaly_alerts
            (timestamp, is_anomaly, confidence, attack_type, protocol, category, severity, recommended_action, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            alert_data['timestamp'],
            alert_data['is_anomaly'],
            alert_data.get('confidence'),
            alert_data.get('attack_type'),
            alert_data.get('protocol'),
            alert_data.get('category'),
            alert_data.get('severity', 'medium'),
            alert_data.get('recommended_action', 'Investigate'),
            'Active'
        ))
        conn.commit()
        conn.close()

    # Note:
    # total_packets is kept as the database column name,
    # but in this project it represents one simulated connection.
    def save_traffic_log(self, traffic_log):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO traffic_logs
            (timestamp, protocol_type, service, flag, duration,
            total_packets, total_bytes, normal_traffic,
            anomalous_traffic, protocol_tcp, protocol_udp, protocol_icmp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(traffic_log.get('timestamp', '')),
            str(traffic_log.get('protocol_type', '-')),
            str(traffic_log.get('service', '-')),
            str(traffic_log.get('flag', '-')),
            int(traffic_log.get('duration', 0)),
            int(traffic_log.get('total_packets', 0)),
            int(traffic_log.get('total_bytes', 0)),
            int(traffic_log.get('normal_traffic', 0)),
            int(traffic_log.get('anomalous_traffic', 0)),
            int(traffic_log.get('protocol_tcp', 0)),
            int(traffic_log.get('protocol_udp', 0)),
            int(traffic_log.get('protocol_icmp', 0))
        ))

        conn.commit()
        conn.close()
    
    #get attack type distribution for API
    def get_attack_type_distribution(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT
                attack_type,
                COUNT(*) as count
            FROM anomaly_alerts
            WHERE attack_type IS NOT NULL
            GROUP BY attack_type
        ''')
        data = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return data
    
    def update_alert_status(self, alert_id, status):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE anomaly_alerts
            SET status = ?
            WHERE id = ?
        """, (status, alert_id))

        conn.commit()
        conn.close()