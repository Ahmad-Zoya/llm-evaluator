from dotenv import load_dotenv
import os
load_dotenv()

import groq
c = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))
print("Available Groq models:")
for m in c.models.list().data:
    print(" ", m.id)