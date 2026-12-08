from argparse import Namespace

from eval.run_eval import run_eval, run_eval_llm_judge_ddp, run_eval_tf_csv
from train.train_lora import train
from utils.misc import parse_command_line

        
def run(args: Namespace):    
    if args.tf_forecast_csv:
        run_eval_tf_csv(args)
    elif args.ddp_judge:
        run_eval_llm_judge_ddp(args)
    elif args.evaluate:
        run_eval(args)
    else:
        train(args)


if __name__ == "__main__":
    args = parse_command_line()
    run(args)

