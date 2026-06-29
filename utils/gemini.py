from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv('api')
client = genai.Client(api_key=GEMINI_API_KEY)

def translate_sign_to_sentence(sign_words):
    
    """
    ส่ง list ของคำภาษามือไปให้ Gemini แปลงเป็นประโยคเต็ม ๆ ภาษาไทย
    """
    if not sign_words:
        return ""
    
    prompt = f"""
    คุณเป็นล่ามภาษามือ กรุณาแปลงลิสต์คำภาษามือที่ให้มาเป็นประโยคภาษาไทยที่ถูกต้องและสมบูรณ์
    - ให้ใช้ไวยากรณ์ภาษาไทยที่ถูกต้อง
    - แปลงคำจากโครงสร้างภาษามือ (เรียงแบบ กรรม–ประธาน–กริยา) เป็นประโยคภาษาไทยที่อ่านเข้าใจง่าย
    - คงลักษณะคำถามหรือคำบอกเล่าของประโยคไว้
    - ถ้าประโยคลงท้ายด้วยคำว่า "คุณ" หรือมีคำจำพวก "ทำไม", "อะไร", "ใคร", "ยังไง", "อย่างไร", "ที่ไหน", "เมื่อไร" ให้ถือว่าเป็นคำถาม
    - ถ้าไม่มีคำเหล่านี้ ให้ถือว่าเป็นคำบอกเล่า
    - เขียนออกมาแค่ประโยคเท่านั้น ไม่ต้องเพิ่มคำอธิบายหรือความคิดเห็นใด ๆ
    ลิสต์คำภาษามือ: {sign_words}
    """


    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return response.text.strip()