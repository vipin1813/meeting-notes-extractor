import pyttsx3

# 🎤 Short meeting planning script for testing
script = """
This is a task planning meeting.
At 10 AM, Priya and Anil will discuss the project updates.
Priya will prepare the draft report by tomorrow.
Anil will review the budget and share feedback by Friday.
Thank you everyone.
"""

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Save audio file in current folder
output_file = "task_planning_meeting.mp3"
engine.save_to_file(script, output_file)

# Generate and save
engine.runAndWait()

print(f"✅ Audio file generated: {output_file}")

