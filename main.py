# import os
# from openai import OpenAI
# from dotenv import load_dotenv

# load_dotenv(override=True)

# apikey = os.getenv("OPENAI_API_KEY")

# chat_gpt = OpenAI(api_key=apikey)

# response = chat_gpt.chat.completions.create(model="gpt-4.1-mini", messages=[{"role":"system", "content":"you are a helpfull assistant"},
#                                             {"role":"user","content":"what is docker"}])
# print(response.choices[0].message.content)


from src.factory import get_provider


provider = get_provider("llama")
result = provider.generate("what is yoour name")
print(result)