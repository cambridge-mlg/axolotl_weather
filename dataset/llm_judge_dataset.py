import json
import torch


class LLMJudgeDataset(torch.utils.data.Dataset):
    def __init__(self,
                 responses_path: str):        
        self.responses_path = responses_path
        self._load_data()        
            
    def _load_data(self):
        with open(self.responses_path, "r") as f:
            data = json.load(f)
        self.response_ans_dict = [{"prediction": pred, "ground_truth": ans, "fname": fname} 
                                  for pred, ans, fname in zip(data["predictions"], data["ground_truths"], data["fnames"])]

    def __len__(self):
        return len(self.response_ans_dict)
    
    def __getitem__(self, idx: int):
        return self.response_ans_dict[idx].copy() 

    