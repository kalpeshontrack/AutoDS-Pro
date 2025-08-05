import os
import io
import pandas as pd
import sqlalchemy
from sqlalchemy import create_engine, text
import psycopg2
import pymysql
import sqlite3
import streamlit as st

class DatabaseConnector:
    """Database connectivity utilities for various database types"""
    
    def __init__(self):
        self.connection = None
        self.engine = None
        self.db_type = None
    
    def connect_from_env(self):
        """Connect using environment variables"""
        try:
            # Try DATABASE_URL first
            database_url = os.getenv("DATABASE_URL")
            if database_url:
                self.engine = create_engine(database_url)
                self.connection = self.engine.connect()
                self.db_type = self._get_db_type_from_url(database_url)
                return True
            
            # Try individual environment variables
            host = os.getenv("PGHOST", "localhost")
            port = os.getenv("PGPORT", "5432")
            database = os.getenv("PGDATABASE")
            username = os.getenv("PGUSER")
            password = os.getenv("PGPASSWORD")
            
            if all([host, database, username, password]):
                return self.connect(
                    db_type="postgresql",
                    host=host,
                    port=int(port),
                    database=database,
                    username=username,
                    password=password
                )
            
            return False
            
        except Exception as e:
            st.error(f"❌ Environment connection failed: {str(e)}")
            return False
    
    def connect(self, db_type, host, port, database, username, password):
        """Connect to database with provided credentials"""
        try:
            self.db_type = db_type.lower()
            
            if self.db_type == "postgresql":
                connection_string = f"postgresql://{username}:{password}@{host}:{port}/{database}"
            elif self.db_type == "mysql":
                connection_string = f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"
            elif self.db_type == "sqlite":
                connection_string = f"sqlite:///{database}"
            else:
                raise ValueError(f"Unsupported database type: {db_type}")
            
            self.engine = create_engine(connection_string)
            self.connection = self.engine.connect()
            
            # Test connection
            result = self.connection.execute(text("SELECT 1"))
            result.fetchone()
            
            return True
            
        except Exception as e:
            st.error(f"❌ Database connection failed: {str(e)}")
            return False
    
    def get_tables(self):
        """Get list of tables in the database"""
        try:
            if not self.connection:
                return []
            
            if self.db_type == "postgresql":
                query = """
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public'
                ORDER BY table_name
                """
            elif self.db_type == "mysql":
                query = "SHOW TABLES"
            elif self.db_type == "sqlite":
                query = """
                SELECT name 
                FROM sqlite_master 
                WHERE type='table' 
                ORDER BY name
                """
            else:
                return []
            
            result = self.connection.execute(text(query))
            tables = [row[0] for row in result.fetchall()]
            return tables
            
        except Exception as e:
            st.error(f"❌ Error fetching tables: {str(e)}")
            return []
    
    def get_table_schema(self, table_name):
        """Get schema information for a specific table"""
        try:
            if not self.connection:
                return None
            
            if self.db_type == "postgresql":
                query = """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_name = :table_name
                ORDER BY ordinal_position
                """
            elif self.db_type == "mysql":
                query = """
                SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_NAME = :table_name
                ORDER BY ORDINAL_POSITION
                """
            elif self.db_type == "sqlite":
                query = f"PRAGMA table_info({table_name})"
            else:
                return None
            
            if self.db_type == "sqlite":
                result = self.connection.execute(text(query))
                schema = []
                for row in result.fetchall():
                    schema.append({
                        'column_name': row[1],
                        'data_type': row[2],
                        'is_nullable': 'YES' if row[3] == 0 else 'NO'
                    })
            else:
                result = self.connection.execute(text(query), {"table_name": table_name})
                schema = []
                for row in result.fetchall():
                    schema.append({
                        'column_name': row[0],
                        'data_type': row[1],
                        'is_nullable': row[2]
                    })
            
            return schema
            
        except Exception as e:
            st.error(f"❌ Error fetching table schema: {str(e)}")
            return None
    
    def get_table_data(self, table_name, limit=1000):
        """Get data from a specific table"""
        try:
            if not self.connection:
                return None
            
            query = f"SELECT * FROM {table_name} LIMIT {limit}"
            df = pd.read_sql_query(query, self.connection)
            return df
            
        except Exception as e:
            st.error(f"❌ Error fetching table data: {str(e)}")
            return None
    
    def execute_query(self, query, limit=1000):
        """Execute a custom SQL query"""
        try:
            if not self.connection:
                return None
            
            # Add limit if not present in SELECT queries
            query_lower = query.lower().strip()
            if query_lower.startswith('select') and 'limit' not in query_lower:
                query += f" LIMIT {limit}"
            
            df = pd.read_sql_query(query, self.connection)
            return df
            
        except Exception as e:
            st.error(f"❌ Query execution failed: {str(e)}")
            return None
    
    def validate_query(self, query):
        """Validate SQL query syntax without executing"""
        try:
            if not self.connection:
                return False, "No database connection"
            
            # Try to explain the query without executing it
            if self.db_type == "postgresql":
                explain_query = f"EXPLAIN {query}"
            elif self.db_type == "mysql":
                explain_query = f"EXPLAIN {query}"
            elif self.db_type == "sqlite":
                explain_query = f"EXPLAIN QUERY PLAN {query}"
            else:
                return True, "Query validation not supported for this database type"
            
            result = self.connection.execute(text(explain_query))
            result.fetchall()
            
            return True, "Query is valid"
            
        except Exception as e:
            return False, str(e)
    
    def get_database_info(self):
        """Get general database information"""
        try:
            if not self.connection:
                return {}
            
            info = {
                'database_type': self.db_type,
                'connected': True
            }
            
            if self.db_type == "postgresql":
                # Get PostgreSQL version
                result = self.connection.execute(text("SELECT version()"))
                version = result.fetchone()[0]
                info['version'] = version
                
                # Get database size
                result = self.connection.execute(text("SELECT pg_size_pretty(pg_database_size(current_database()))"))
                size = result.fetchone()[0]
                info['database_size'] = size
                
            elif self.db_type == "mysql":
                # Get MySQL version
                result = self.connection.execute(text("SELECT VERSION()"))
                version = result.fetchone()[0]
                info['version'] = version
                
            elif self.db_type == "sqlite":
                # Get SQLite version
                result = self.connection.execute(text("SELECT sqlite_version()"))
                version = result.fetchone()[0]
                info['version'] = version
            
            return info
            
        except Exception as e:
            return {'error': str(e)}
    
    def close_connection(self):
        """Close database connection"""
        try:
            if self.connection:
                self.connection.close()
            if self.engine:
                self.engine.dispose()
            
            self.connection = None
            self.engine = None
            self.db_type = None
            
        except Exception as e:
            st.error(f"❌ Error closing connection: {str(e)}")
    
    def _get_db_type_from_url(self, database_url):
        """Extract database type from connection URL"""
        if database_url.startswith('postgresql://') or database_url.startswith('postgres://'):
            return 'postgresql'
        elif database_url.startswith('mysql://'):
            return 'mysql'
        elif database_url.startswith('sqlite://'):
            return 'sqlite'
        else:
            return 'unknown'
    
    def get_sample_queries(self, table_name):
        """Generate sample queries for a table"""
        if not table_name:
            return []
        
        sample_queries = [
            f"SELECT * FROM {table_name} LIMIT 10",
            f"SELECT COUNT(*) FROM {table_name}",
            f"SELECT * FROM {table_name} WHERE {{column}} = '{{value}}'",
            f"SELECT {{column}}, COUNT(*) FROM {table_name} GROUP BY {{column}}",
            f"SELECT * FROM {table_name} ORDER BY {{column}} DESC LIMIT 5"
        ]
        
        return sample_queries
    
    def export_query_results(self, query, format_type='csv'):
        """Export query results to different formats"""
        try:
            df = self.execute_query(query)
            if df is None:
                return None
            
            if format_type == 'csv':
                return df.to_csv(index=False)
            elif format_type == 'json':
                return df.to_json(orient='records')
            elif format_type == 'excel':
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                    df.to_excel(writer, sheet_name='Query Results', index=False)
                return output.getvalue()
            else:
                return None
                
        except Exception as e:
            st.error(f"❌ Export failed: {str(e)}")
            return None
    
    def get_table_statistics(self, table_name):
        """Get statistical information about a table"""
        try:
            if not self.connection:
                return {}
            
            stats = {}
            
            # Row count
            count_query = f"SELECT COUNT(*) FROM {table_name}"
            result = self.connection.execute(text(count_query))
            stats['row_count'] = result.fetchone()[0]
            
            # Column count
            schema = self.get_table_schema(table_name)
            stats['column_count'] = len(schema) if schema else 0
            
            # Get sample data for analysis
            sample_query = f"SELECT * FROM {table_name} LIMIT 100"
            sample_df = pd.read_sql_query(sample_query, self.connection)
            
            if not sample_df.empty:
                stats['numeric_columns'] = len(sample_df.select_dtypes(include=['number']).columns)
                stats['text_columns'] = len(sample_df.select_dtypes(include=['object']).columns)
                stats['null_values'] = sample_df.isnull().sum().sum()
            
            return stats
            
        except Exception as e:
            st.error(f"❌ Error getting table statistics: {str(e)}")
            return {}

class QueryBuilder:
    """Helper class for building SQL queries"""
    
    @staticmethod
    def build_select_query(table_name, columns=None, where_conditions=None, 
                          order_by=None, limit=None):
        """Build a SELECT query"""
        query_parts = []
        
        # SELECT clause
        if columns:
            columns_str = ", ".join(columns)
        else:
            columns_str = "*"
        
        query_parts.append(f"SELECT {columns_str}")
        query_parts.append(f"FROM {table_name}")
        
        # WHERE clause
        if where_conditions:
            where_str = " AND ".join(where_conditions)
            query_parts.append(f"WHERE {where_str}")
        
        # ORDER BY clause
        if order_by:
            query_parts.append(f"ORDER BY {order_by}")
        
        # LIMIT clause
        if limit:
            query_parts.append(f"LIMIT {limit}")
        
        return " ".join(query_parts)
    
    @staticmethod
    def build_aggregation_query(table_name, group_by_columns, 
                               aggregation_functions, where_conditions=None):
        """Build an aggregation query"""
        query_parts = []
        
        # SELECT clause with aggregations
        select_items = group_by_columns.copy()
        for func, column in aggregation_functions:
            select_items.append(f"{func}({column}) as {func}_{column}")
        
        select_str = ", ".join(select_items)
        query_parts.append(f"SELECT {select_str}")
        query_parts.append(f"FROM {table_name}")
        
        # WHERE clause
        if where_conditions:
            where_str = " AND ".join(where_conditions)
            query_parts.append(f"WHERE {where_str}")
        
        # GROUP BY clause
        if group_by_columns:
            group_by_str = ", ".join(group_by_columns)
            query_parts.append(f"GROUP BY {group_by_str}")
        
        return " ".join(query_parts)
    
    @staticmethod
    def build_join_query(main_table, join_table, join_condition, 
                        join_type="INNER", columns=None):
        """Build a JOIN query"""
        query_parts = []
        
        # SELECT clause
        if columns:
            columns_str = ", ".join(columns)
        else:
            columns_str = "*"
        
        query_parts.append(f"SELECT {columns_str}")
        query_parts.append(f"FROM {main_table}")
        query_parts.append(f"{join_type} JOIN {join_table} ON {join_condition}")
        
        return " ".join(query_parts)
