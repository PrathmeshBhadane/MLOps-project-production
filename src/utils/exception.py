import sys
from typing import Optional, Type


def format_error_message(error: Exception, error_detail: sys) -> str:
    """
    Extracts precise file name, line number, and error message from sys.exc_info() or traceback.
    """
    _, _, exc_tb = error_detail.exc_info()
    
    if exc_tb is not None:
        filename = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
    else:
        filename = "Unknown"
        line_number = 0
        
    error_message = (
        f"Error occurred in script [{filename}] "
        f"at line number [{line_number}]: {str(error)}"
    )
    return error_message


class MLOpsException(Exception):
    """
    Custom exception handler for the MLOps Platform providing standardized,
    detailed error context across all services and pipelines.
    """

    def __init__(self, error_message: str, error_detail: Optional[Type[sys]] = None):
        super().__init__(error_message)
        if error_detail is not None and hasattr(error_detail, "exc_info"):
            self.error_message = format_error_message(
                Exception(error_message), error_detail
            )
        else:
            self.error_message = error_message

    def __str__(self) -> str:
        return self.error_message
