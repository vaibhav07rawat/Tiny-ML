import threading

class JobTracker:
    def __init__(self):
        self._jobs = {}
        self._lock = threading.Lock()

    def create_job(self, job_id: str):
        with self._lock:
            self._jobs[job_id] = {
                "status": "PENDING",
                "progress": 0,
                "logs": ["Job initialized."],
                "metrics": None,
                "error": None
            }

    def update_job(self, job_id: str, status: str = None, progress: int = None, log_line: str = None, metrics: dict = None, error: str = None):
        with self._lock:
            if job_id not in self._jobs:
                self._jobs[job_id] = {
                    "status": "PENDING",
                    "progress": 0,
                    "logs": [],
                    "metrics": None,
                    "error": None
                }
            
            job = self._jobs[job_id]
            if status:
                job["status"] = status
            if progress is not None:
                job["progress"] = progress
            if log_line:
                job["logs"].append(log_line)
            if metrics:
                job["metrics"] = metrics
            if error:
                job["error"] = error

    def get_job(self, job_id: str) -> dict:
        with self._lock:
            return self._jobs.get(job_id)

job_tracker = JobTracker()
