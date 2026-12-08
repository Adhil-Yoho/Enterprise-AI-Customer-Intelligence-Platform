from spacy.matcher import PhraseMatcher


SKILL_VOCABULARY = {
    "programming_languages": {
        "Python": ["Python"],
        "Java": ["Java"],
        "C++": ["C++"],
        "C#": ["C#"],
        "JavaScript": ["JavaScript"],
        "SQL": ["SQL"],
        "VBA": ["VBA"],
        "HTML": ["HTML"],
        "CSS": ["CSS"],
        "VB.NET": ["VB.NET", "VB Net"],
        "PowerShell": ["PowerShell"],
    },

    "databases": {
        "Oracle": ["Oracle Database", "Oracle"],
        "MySQL": ["MySQL"],
        "PostgreSQL": ["PostgreSQL"],
        "SQL Server": ["SQL Server", "Microsoft SQL Server"],
        "MongoDB": ["MongoDB"],
    },

    "cloud_and_devops": {
        "AWS": ["AWS", "Amazon Web Services"],
        "Azure": ["Microsoft Azure", "Azure"],
        "Docker": ["Docker"],
        "Kubernetes": ["Kubernetes"],
        "Linux": ["Linux"],
        "Windows": ["Windows"],
        "VMware": ["VMware", "VMWare"],
        "Hyper-V": ["Hyper-V"],
    },

    "business_intelligence": {
        "Power BI": ["Power BI", "PowerBI"],
        "Tableau": ["Tableau"],
        "QlikView": ["QlikView"],
        "Qlik Sense": ["Qlik Sense", "QlikSense"],
        "SSRS": ["SSRS"],
        "SSIS": ["SSIS"],
        "SSAS": ["SSAS"],
        "Excel": ["Microsoft Excel", "Excel"],
        "Crystal Reports": ["Crystal Reports"],
        "Looker": ["Looker"],
    },

    "enterprise_technology": {
        "ERP": ["ERP"],
        "CRM": ["CRM"],
        "RPA": ["RPA", "Robotic Process Automation"],
        "ETL": ["ETL"],
        "EDI": ["EDI"],
        "SharePoint": ["SharePoint", "Sharepoint"],
        "Active Directory": ["Active Directory"],
        "Automation Anywhere": ["Automation Anywhere"],
        "QMS": ["QMS"],
        "CMMS": ["CMMS"],
    },

    "ai_and_data": {
        "Machine Learning": ["Machine Learning"],
        "Deep Learning": ["Deep Learning"],
        "Natural Language Processing": [
            "Natural Language Processing",
            "NLP",
        ],
        "PyTorch": ["PyTorch"],
        "TensorFlow": ["TensorFlow"],
        "Scikit-learn": ["Scikit-learn", "sklearn"],
        "LangChain": ["LangChain"],
        "Retrieval-Augmented Generation": [
            "Retrieval-Augmented Generation",
            "RAG",
        ],
        "Hugging Face": ["Hugging Face"],
    },
}


def build_skill_matcher(nlp):

    matcher = PhraseMatcher(
        nlp.vocab,
        attr="LOWER",
    )

    skill_categories = {}

    for category, skills in SKILL_VOCABULARY.items():

        for canonical_name, aliases in skills.items():

            patterns = [
                nlp.make_doc(alias)
                for alias in aliases
            ]

            matcher.add(canonical_name, patterns)

            skill_categories[canonical_name] = category

    return matcher, skill_categories


def extract_skills(text, nlp, matcher, skill_categories):

    doc = nlp.make_doc(text)

    matches = matcher(doc)

    extracted = []

    for match_id, start, end in matches:

        canonical_name = nlp.vocab.strings[match_id]

        extracted.append({
            "skill": canonical_name,
            "category": skill_categories[canonical_name],
            "matched_text": doc[start:end].text,
            "start_char": doc[start].idx,
            "end_char": doc[end - 1].idx + len(doc[end - 1]),
        })

    return extracted
