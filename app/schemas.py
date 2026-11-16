from datetime import datetime
from pydantic import BaseModel, Field, field_validator
class CouncilIn(BaseModel):
    question: str = Field(min_length=1,max_length=8000)
    @field_validator('question')
    @classmethod
    def trim(cls,v):
        v=v.strip()
        if not v: raise ValueError('question must not be blank')
        if len(v)>8000: raise ValueError('question exceeds 8000 characters')
        return v
class Accepted(BaseModel): session_id:str; status:str; status_url:str
class SlotOut(BaseModel): expert_slot:str; requested_provider:str; requested_model:str; actual_provider:str|None=None; actual_model:str|None=None; status:str; text:str|None=None; error_code:str|None=None; error_message:str|None=None; duration_ms:int|None=None; truncated:bool=False
class JudgeOut(BaseModel): status:str; requested_provider:str; requested_model:str; actual_provider:str|None=None; actual_model:str|None=None; text:str|None=None; error_code:str|None=None; error_message:str|None=None; duration_ms:int|None=None; truncated:bool=False
class CouncilOut(BaseModel): session_id:str; question:str; status:str; phase:str; created_at:datetime; updated_at:datetime; started_at:datetime|None; finished_at:datetime|None; duration_ms:int|None; min_success:int; retry_of_session_id:str|None; error_code:str|None; error_message:str|None; experts:list[SlotOut]; judge:JudgeOut|None; warnings:list[str]
class HistoryItem(BaseModel): session_id:str; question:str; status:str; phase:str; created_at:datetime; duration_ms:int|None; error_code:str|None
class HistoryOut(BaseModel): items:list[HistoryItem]; total:int; limit:int; offset:int
class HealthOut(BaseModel): status:str; accepting:bool; reason:str|None=None; active:int
