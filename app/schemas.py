from pydantic import BaseModel


class ProcessMetadata(BaseModel):
    masked_regions: int
    matched_rules: list[str]
    deskew_applied: bool
