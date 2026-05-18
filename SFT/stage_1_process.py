import json
import re
from copy import deepcopy
from tqdm import tqdm
from transformers import AutoTokenizer, AutoProcessor

tokenizer_path = "Qwen/Qwen3-4B"
print("tokenizer_path: ", tokenizer_path)


def read_json(file_path):
    """Read a JSON file and return the parsed data."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, file_path):
    """Save data to a formatted JSON file."""
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

def process_hf_data(raw_data):
    new_data = []
    for item in raw_data:
        new_item = deepcopy({
            # "traj_type": item["traj_type"],
            # "task_info": item["task_info"],
            "tools": item["tools"],
            "messages": item["messages"],
            # "user_messages": json.loads(item["user_messages"]),
            # "steps": item["steps"],
        })
        new_data.append(new_item)
    return new_data

def messages_to_text(tools, messages):
    """
    Convert messages (and optionally tools) to formatted text using the tokenizer's chat template.
    Args:
        tools (list or None): List of tool definitions (function schemas)
        messages (list): List of message dictionaries with roles and content
        
    Returns:
        str: Formatted text string using the chat template
    """
    # TODO: modify the tokenizer path by yourself
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tools is not None:
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False,
            add_generation_prompt=True,
            tools=tools)
    else:
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False,
            add_generation_prompt=True)
    return text


def text_to_messages(text):
    """Based on the special markers <|im_start|>role\ncontent<|im_end|>, the text is parsed back into messages containing only user, assistant, and content."""
    messages = []
    
    # Use regex to extract all role and content pairs from the template format
    # Pattern matches <|im_start|>role\ncontent<|im_end|>
    pattern = r'<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>'
    matches = re.findall(pattern, text, re.DOTALL)
    
    for role, content in matches:
        content = content.strip()
        if role in ['system', 'user', 'assistant']:
            messages.append({
                'role': role,
                'content': content
            })
    return messages


def keep_think_history(messages_raw, messages_convert):
    """
    Preserve the thinking content for each assistant content in the messages.
    
    Most thinking models automatically strip out reasoning_content when applying chat templates.
    This function restores the reasoning_content by combining it with the response_content
    in the Qwen3 format: <think>\n{reasoning_content}\n</think>\n\n{response_content}
    """
    assert len(messages_raw) == len(messages_convert)
    messages_raw = deepcopy(messages_raw)
    messages_convert = deepcopy(messages_convert)
    new_messages = []
    for j in tqdm(range(len(messages_convert))):
        role = messages_convert[j]["role"]
        if role == "user" or role == "system":
            new_messages.append(deepcopy(messages_convert[j]))
        elif role == "assistant":
            # Restore reasoning_content from raw messages and combine with response_content
            reasoning_content = messages_raw[j]["reasoning_content"].strip()
            response_content = messages_convert[j]["content"].strip()
            content = f"<think>\n{reasoning_content}\n</think>\n\n{response_content}"
            new_messages.append({
                "role": "assistant",
                "content": content
            })
        else:
            print(f"role: {role} is not supported")
            raise ValueError(f"role: {role} is not supported")
    return new_messages
    

def main(read_file_path, save_file_path, is_keep_think_history=True):
    raw_data = read_json(read_file_path)
    data = process_hf_data(raw_data)
    new_data = []
    for item in tqdm(data):
        # Keep a copy of raw messages for restoring reasoning_content if needed
        messages_raw = deepcopy(item["messages"])
        new_item = deepcopy(item)
        
        # Convert messages with tools to formatted text, then parse back to extract plain messages
        raw_text = messages_to_text(item["tools"], item["messages"])
        new_messages = text_to_messages(raw_text)
        
        # Optional: Verify that conversion is consistent
        # new_text = messages_to_text(None, new_messages)
        # if not raw_text == new_text:
        #     print("warning: raw_text != new_text")
        #     continue
        
        # Optionally preserve reasoning_content for thinking models
        if is_keep_think_history:
            try:
                new_messages = keep_think_history(messages_raw=messages_raw, messages_convert=new_messages)
            except:
                continue
        
        new_item["messages"] = new_messages
        new_data.append(new_item)
    print("save_file_path: ", save_file_path)
    save_json(new_data, save_file_path)


if __name__ == "__main__":
    # Setting
    read_file_path = "data_path"
    is_keep_think_history = True
    save_file_path = read_file_path.replace(".json", f"_apply_qwen3_template.json")
    # Run
    main(read_file_path, save_file_path, is_keep_think_history)
