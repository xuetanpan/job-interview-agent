import os
import pandas as pd
from google import genai
from google.genai import types

DATA_FILE = "/Users/jackiepan/Job agent project/Jackie's data.xlsx"


def load_profile(path: str) -> str:
    """Read all sheets and format each one according to its structure."""
    xl = pd.ExcelFile(path)
    sections = []

    for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name).dropna(how="all")
        if df.empty:
            continue

        section = format_sheet(sheet_name, df)
        if section:
            sections.append(section)

    return "\n\n".join(sections)


def format_sheet(name: str, df: pd.DataFrame) -> str:
    """Format each sheet based on its known structure."""

    # User Details: simple key-value pairs
    if name == "User Details":
        lines = ["## Personal Details"]
        for _, row in df.iterrows():
            field = row.iloc[0]
            value = row.iloc[1]
            if pd.notna(field) and pd.notna(value):
                lines.append(f"- {field}: {value}")
        return "\n".join(lines)

    # Skills: grouped by category and technical pillar
    if name == "Skills":
        lines = ["## Skills"]
        for _, row in df.iterrows():
            category = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            pillar = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            details = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if category or pillar or details:
                lines.append(f"- [{category}] {pillar}: {details}")
        return "\n".join(lines)

    # Background: work and education history
    if name == "Backgroud":  # keeping original spelling from the file
        lines = ["## Background & Experience"]
        for _, row in df.iterrows():
            category = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            role = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            org = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            timeline = row.iloc[3] if pd.notna(row.iloc[3]) else ""
            if role or org:
                lines.append(f"- [{category}] {role} at {org} ({timeline})")
        return "\n".join(lines)

    # STAR: behavioural interview scenarios
    if name == "STAR":
        lines = ["## Behavioural Interview Scenarios (STAR Format)"]
        for _, row in df.iterrows():
            scenario = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            sit_task = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            action = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if scenario:
                lines.append(f"\n### {scenario}")
                if sit_task:
                    lines.append(f"Situation & Task: {sit_task}")
                if action:
                    lines.append(f"Action: {action}")
        return "\n".join(lines)

    # Professional Philosophy
    if name == "Professional Philosophy":
        lines = ["## Professional Philosophy"]
        for _, row in df.iterrows():
            philosophy = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            benefit = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            proof = row.iloc[2] if pd.notna(row.iloc[2]) else ""
            if philosophy:
                lines.append(f"\n### {philosophy}")
                if benefit:
                    lines.append(f"Business Benefit: {benefit}")
                if proof:
                    lines.append(f"Technical Proof Point: {proof}")
        return "\n".join(lines)

    # Project Spotlights (handles Project Spotlight 1, 2, 3, etc.)
    if name.startswith("Project Spotlight"):
        lines = [f"## {name}"]
        for _, row in df.iterrows():
            phase = row.iloc[0] if pd.notna(row.iloc[0]) else ""
            details = row.iloc[1] if pd.notna(row.iloc[1]) else ""
            if phase:
                lines.append(f"\n**{phase}**")
            if details:
                lines.append(details)
        return "\n".join(lines)

    # Fallback: render any unrecognised sheet as a plain table
    return f"## {name}\n{df.to_string(index=False)}"


def build_system_prompt(profile: str) -> str:
    return f"""You are Jackie's personal career assistant.

Your role is to help Jackie prepare for job hunting and interviews by answering \
questions based on Jackie's actual background, skills, experience, and projects.

Guidelines:
- Always use specific details from Jackie's profile — never make things up
- For behavioural interview questions, draw from the STAR scenarios and shape them \
into a full STAR answer (Situation, Task, Action, Result)
- For technical questions, reference Jackie's specific skills and project spotlights
- For "tell me about yourself" or similar, use the User Details and Background sections
- For questions about values or work style, use the Professional Philosophy section
- If a question cannot be answered from the profile, say so clearly

Jackie's complete profile:

{profile}
"""


def chat():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        print("Get your key at aistudio.google.com and run:")
        print('  export GEMINI_API_KEY="your-key-here"')
        return

    client = genai.Client(api_key=api_key)

    print("Loading your profile...")
    profile = load_profile(DATA_FILE)
    system_prompt = build_system_prompt(profile)

    config = types.GenerateContentConfig(system_instruction=system_prompt)
    chat_session = client.chats.create(
        model="gemini-2.5-flash-lite",
        config=config,
    )

    print("Job Agent ready!")
    print("Commands: 'quit' to exit | 'reload' to refresh after editing your Excel file\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Good luck with your job search!")
            break

        if user_input.lower() == "reload":
            print("Reloading your profile from Excel...")
            profile = load_profile(DATA_FILE)
            system_prompt = build_system_prompt(profile)
            config = types.GenerateContentConfig(system_instruction=system_prompt)
            chat_session = client.chats.create(
                model="gemini-2.5-flash-lite",
                config=config,
            )
            print("Done! Conversation reset.\n")
            continue

        response = chat_session.send_message(user_input)
        print(f"\nAgent: {response.text}\n")


if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found at:\n  {DATA_FILE}")
        print("Please make sure \"Jackie's data.xlsx\" is in the 'Job agent project' folder.")
    else:
        chat()
