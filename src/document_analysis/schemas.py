from pydantic import BaseModel, Field,field_validator

class EducationItem(BaseModel):
    qualification: str | None = None
    institution: str | None = None
    year: str | None = None

    @field_validator("year", mode="before")
    @classmethod
    def normalize_year(cls, value):
        if isinstance(value, int):
            return str(value)

        return value


class ExperienceItem(BaseModel):
    job_title: str | None = None
    organization: str | None = None
    duration: str | None = None
    responsibilities: list[str] = Field(default_factory=list)


class CertificationItem(BaseModel):
    name: str
    status: str | None = None
    issuer: str | None = None
    year: str | None = None

    @field_validator("year", mode="before")
    @classmethod
    def normalize_year(cls, value):
        if isinstance(value, int):
            return str(value)
    
        return value


class EvidenceItem(BaseModel):
    criterion: str
    evidence: str
    source_file: str
    page_number: int | None = None


class CandidateDocumentAnalysis(BaseModel):
    candidate_name: str | None = None
    contact_information: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    certifications: list[CertificationItem] = Field(default_factory=list)
    strengths_supported_by_evidence: list[EvidenceItem] = Field(default_factory=list)
    information_gaps: list[str] = Field(default_factory=list)
    criterion_evidence: list[EvidenceItem] = Field(default_factory=list)

    summary: str
    human_review_required: bool = True