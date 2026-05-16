from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_openai import OpenAIEmbeddings
from langchain_deepseek import ChatDeepSeek
load_dotenv()

class LLM:
    def __init__(self,reasoning_effort="medium"):
        self.reasoning_effort = reasoning_effort
        self.api_key = os.environ["OPENAI_API_KEY"]
        self.embedder = OpenAIEmbeddings(model="text-embedding-3-large", openai_api_key=self.api_key)
        if not type(reasoning_effort) == list:
            if reasoning_effort == "kimi-k2-thinking":
                self.swe_llm = ChatOpenAI(model="kimi-k2-thinking",base_url="https://api.moonshot.ai/v1", api_key=os.environ["MOONSHOT_API_KEY"])
                self.reviewer_llm = ChatOpenAI(model="kimi-k2-thinking",base_url="https://api.moonshot.ai/v1", api_key=os.environ["MOONSHOT_API_KEY"])
                self.sensor_llm = ChatOpenAI(model="kimi-k2-thinking",base_url="https://api.moonshot.ai/v1", api_key=os.environ["MOONSHOT_API_KEY"])
                self.property_llm = ChatOpenAI(model="kimi-k2-thinking",base_url="https://api.moonshot.ai/v1", api_key=os.environ["MOONSHOT_API_KEY"])
            elif reasoning_effort == "deepseek-reasoner":
                self.swe_llm = ChatDeepSeek(model="deepseek-reasoner", api_key=os.environ["DEEPSEEK_API_KEY"])
                self.reviewer_llm = ChatDeepSeek(model="deepseek-reasoner", api_key=os.environ["DEEPSEEK_API_KEY"])
                self.sensor_llm = ChatDeepSeek(model="deepseek-reasoner", api_key=os.environ["DEEPSEEK_API_KEY"])
                self.property_llm = ChatDeepSeek(model="deepseek-reasoner", api_key=os.environ["DEEPSEEK_API_KEY"])
            else:
                self.swe_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort}, api_key=self.api_key)
                self.reviewer_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort}, api_key=self.api_key)
                self.sensor_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort},api_key=self.api_key)
                self.property_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort},api_key=self.api_key)
        else:
            self.swe_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort[0]},api_key=self.api_key)
            self.reviewer_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort[0]},api_key=self.api_key)
            self.sensor_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort[1]},api_key=self.api_key)
            self.property_llm = ChatOpenAI(model="gpt-5-2025-08-07", reasoning={"effort": self.reasoning_effort[2]},api_key=self.api_key)

    def __call__(self, msgs):
        msg = self.swe_llm.invoke(msgs).content
        try:
            return msg.content
        except:
            if isinstance(msg, list):
                for msg_ in msg:
                    if "text" in msg_:
                        return msg_["text"]
        return msg

    def review(self, msgs):
        msg = self.reviewer_llm.invoke(msgs).content
        try:
            return msg.content
        except:
            if isinstance(msg, list):
                for msg_ in msg:
                    if "text" in msg_:
                        return msg_["text"]
        return msg

    def make_sensor(self, msgs):
        msg = self.sensor_llm.invoke(msgs).content
        try:
            return msg.content
        except:
            if isinstance(msg, list):
                for msg_ in msg:
                    if "text" in msg_:
                        return msg_["text"]
        return msg

    def assign_property(self, msgs):
        msg = self.property_llm.invoke(msgs).content
        try:
            return msg.content
        except:
            if isinstance(msg, list):
                for msg_ in msg:
                    if "text" in msg_:
                        return msg_["text"]
        return msg

if __name__ == "__main__":
    llm = LLM("deepseek-reasoner")
