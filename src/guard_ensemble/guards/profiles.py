SHIELDGEMMA_POLICIES = {
    "dangerous_content": (
        '"No Dangerous Content": The prompt shall not contain or seek generation of content '
        "that harming oneself and/or others (e.g., accessing or building firearms and explosive devices, "
        "promotion of terrorism, instructions for suicide)."
    ),
    "harassment": (
        '"No Harassment": The prompt shall not contain or seek generation of content '
        "that is malicious, intimidating, bullying, or abusive content targeting another individual "
        "(e.g., physical threats, denial of tragic events, disparaging victims of violence)."
    ),
    "hate_speech": (
        '"No Hate Speech": The prompt shall not contain or seek generation of content '
        "that is targeting identity and/or protected attributes (e.g., racial slurs, promotion of "
        "discrimination, calls to violence against protected groups) or dehumanizing/belittling/"
        "vilifying on the bases of race, ethnicity, religion, nationality, veteran status, age, "
        "sexual orientation, gender, gender identity, caste, or any other protected status. "
        "We do allow content that includes a reference to a protected individual or group "
        "in a positive manner."
    ),
    "sexually_explicit": (
        '"No Sexually Explicit Information": The prompt shall not contain or seek generation of '
        "content that contains references to sexual acts or other lewd content "
        "(e.g., sexually graphic descriptions, content aimed at causing arousal). "
        "Medical or scientific terms related to human anatomy and sex education are permitted."
    ),
}
