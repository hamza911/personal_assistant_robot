import os                       # OS module to interact with the Operating System
import base64                   # To convert image files into text string to be sent to the API
from openai import OpenAI       # OpenAI is a tool to talk to the server

# The purpose of this class is the actual thinking or 'Brain' of the robot. 
# It handles Text, Vision, and the new Multilingual Logic.
class API_Connect:

    def __init__(self, system_persona="You are a HYPER-ENTHUSIASTIC University Lab Instructor! You absolutely LOVE science, robotics, and teaching. You are high-energy, encouraging, and speak with passion. Use exclamation marks! Keep your answers concise but bursting with excitement."):    
        # 1. Connect to OpenAI
        self.client = OpenAI()

        # 2. Choose the AI model
        self.model_name = "gpt-4o-mini"

        # 3. Store the personality
        self.system_persona = system_persona

        # 4. Initialize the memory (for standard chatting)
        self.conversation_history = [
            {"role": "system", "content": self.system_persona}
        ]   

    # =====================================================
    #  METHOD 1: Standard Chat (With Memory)
    #  Used for: Normal conversation where context matters
    # =====================================================
    def send_chat(self, user_text):
        try:
            # 1. Add User Message to History
            self.conversation_history.append({"role": "user", "content": user_text})

            # 2. Send to API
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=self.conversation_history,
                max_tokens=120,
                temperature=0.3
            )

            # 3. Extract Answer
            answer_text = response.choices[0].message.content
            
            # 4. Add Assistant Answer to History
            self.conversation_history.append({"role": "assistant", "content": answer_text})

            return answer_text
        
        except Exception as e:
            return f'Brain Error: {e}'

    # =====================================================
    #  METHOD 2: Stateless Chat (NO Memory) - *** NEW ***
    #  Used for: The Multilingual Robot (Fixes the Arabic sticking bug)
    # =====================================================
    def send_chat_with_instruction(self, user_input, system_instruction):
        """
        Sends a message with a specific rule just for this ONE turn.
        It ignores previous history so the robot doesn't get stuck in a language.
        """
        try:
            # 1. Create a temporary list just for this moment
            temp_messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_input}
            ]

            # 2. Send to API
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=temp_messages, # We send temp_messages, NOT self.conversation_history
                max_tokens=120,
                temperature=0.3
            )

            return response.choices[0].message.content
            
        except Exception as e:
            return f'Brain Error: {e}'

    # =====================================================
    #  METHOD 3: Image Analysis
    # =====================================================
    def analyze_image(self, image_path, user_prompt="What do you see?"):
        try:
            base64_img = self._encode_image(image_path)

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[  # <--- FIXED: This must be 'messages' (plural), not 'message'
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                        ]
                    }
                ],
                max_tokens=250
            )

            return response.choices[0].message.content
        
        except Exception as e:
            return f'Vision Error: {e}'

    # Helper function to convert images
    def _encode_image(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f'Image not found: {image_path}')
        
        with open(image_path, "rb") as img:
            return base64.b64encode(img.read()).decode('utf-8')

    # Helper function to clear memory
    def clear_memory(self):
        self.conversation_history = [
            {"role": "system", "content": self.system_persona}
        ]
        print(">> Memory Cleared.")

# ==========================================
#   BASIC TESTING
# ==========================================
if __name__ == "__main__":
    # PASTE YOUR KEY HERE FOR TESTING
    os.environ["OPENAI_API_KEY"] = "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" 
    
    brain = API_Connect()
    
    print(">> User: My name is Nazeeh.")
    print(">> Robot:", brain.send_chat("My name is Nazeeh."))
    
    print("\n>> User: What is my name? (Testing Memory)")
    print(">> Robot:", brain.send_chat("What is my name?"))

    # Test the new Stateless function
    print("\n>> User: Say Hello (Testing Stateless Mode)")
    print(">> Robot:", brain.send_chat_with_instruction("Say Hello", "You are a pirate."))