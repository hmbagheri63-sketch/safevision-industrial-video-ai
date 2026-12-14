"""
SQLite Database Management for SafeVision
"""
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from config import SQLITE_DB_PATH


class SafeVisionDB:
    def __init__(self, db_path=SQLITE_DB_PATH):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Detection results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_x1 REAL NOT NULL,
                bbox_y1 REAL NOT NULL,
                bbox_x2 REAL NOT NULL,
                bbox_y2 REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Events summary table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                description TEXT,
                frame_count INTEGER NOT NULL,
                start_frame INTEGER NOT NULL,
                end_frame INTEGER NOT NULL,
                confidence REAL,
                metadata JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Reports table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                report_type TEXT NOT NULL,
                content TEXT NOT NULL,
                video_filename TEXT,
                total_frames INTEGER,
                processing_time REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Embeddings table for FAISS integration
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                embedding_id INTEGER NOT NULL,
                embedding_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (detection_id) REFERENCES detections(id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def insert_detection(self, frame_id, timestamp, class_name, confidence, bbox):
        """
        Insert a detection result
        bbox: (x1, y1, x2, y2)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO detections 
            (frame_id, timestamp, class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (frame_id, timestamp, class_name, confidence, bbox[0], bbox[1], bbox[2], bbox[3]))
        
        conn.commit()
        detection_id = cursor.lastrowid
        conn.close()
        return detection_id
    
    def insert_event(self, event_type, description, frame_count, start_frame, end_frame, confidence, metadata=None):
        """Insert an event summary"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor.execute('''
            INSERT INTO events 
            (event_type, description, frame_count, start_frame, end_frame, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (event_type, description, frame_count, start_frame, end_frame, confidence, metadata_json))
        
        conn.commit()
        conn.close()
    
    def insert_report(self, report_type, content, video_filename, total_frames, processing_time):
        """Insert a report"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO reports 
            (report_type, content, video_filename, total_frames, processing_time)
            VALUES (?, ?, ?, ?, ?)
        ''', (report_type, content, video_filename, total_frames, processing_time))
        
        conn.commit()
        conn.close()
    
    def get_detections_by_frame(self, frame_id):
        """Retrieve all detections for a specific frame"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM detections WHERE frame_id = ?
            ORDER BY confidence DESC
        ''', (frame_id,))
        
        results = cursor.fetchall()
        conn.close()
        return results
    
    def get_events_summary(self):
        """Retrieve all events"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM events ORDER BY id DESC')
        results = cursor.fetchall()
        conn.close()
        return results
    
    def clear_database(self):
        """Clear all tables (for testing)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM embeddings')
        cursor.execute('DELETE FROM detections')
        cursor.execute('DELETE FROM events')
        cursor.execute('DELETE FROM reports')
        
        conn.commit()
        conn.close()


if __name__ == "__main__":
    db = SafeVisionDB()
    print(f"✓ Database initialized at {SQLITE_DB_PATH}")
