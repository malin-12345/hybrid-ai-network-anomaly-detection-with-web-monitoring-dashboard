--user table
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

--anomaly alert table
CREATE TABLE IF NOT EXISTS anomaly_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    is_anomaly BOOLEAN DEFAULT,
    timestamp TIMESTAMP NOT NULL,
    confidence FLOAT,
    attack_type TEXT,
    protocol TEXT,
    severity TEXT DEFAULT 'medium',
    status TEXT DEFAULT 'new',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

--traffic log table
CREATE TABLE IF NOT EXISTS traffic_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP NOT NULL,
    total_packets INTEGER,
    total_bytes INTEGER,
    normal_traffic INTEGER,
    anomalous_traffic INTEGER,
    protocol_tcp INTEGER,
    protocol_udp INTEGER,
    protocol_icmp INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

--indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON anomaly_alerts(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON anomaly_alerts(status);
CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON traffic_logs(timestamp);
