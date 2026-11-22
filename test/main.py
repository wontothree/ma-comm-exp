"""Entry point:  python main.py --mode train|infer|both"""
import argparse

from train import live_train_and_visualize


def main():
    parser = argparse.ArgumentParser(description="Multi-Drone Exploration Training & Inference")
    parser.add_argument("--mode", type=str, default="both", choices=["train", "infer", "both"])
    parser.add_argument("--episodes", type=int, default=600, help="Number of training episodes")
    parser.add_argument("--infer_episodes", type=int, default=5, help="Number of inference episodes")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_drone_policy.pt",
                        help="Checkpoint path for inference")
    parser.add_argument("--map_type", type=str, default="random",
                        choices=["random", "open", "pillars", "four_rooms", "corridor_rooms"],
                        help="Map layout used for training (and for inference unless --infer_map is given)")
    parser.add_argument("--infer_map", type=str, default=None,
                        choices=["random", "open", "pillars", "four_rooms", "corridor_rooms"],
                        help="Override the map type at inference time")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no_render", action="store_true", help="Disable GUI during training for maximum speed")
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        live_train_and_visualize(
            total_episodes=args.episodes, save_dir="checkpoints",
            render=not args.no_render, map_type=args.map_type, seed=args.seed,
        )

    if args.mode in ("infer", "both"):
        from infer import run_inference  # imported here so training alone doesn't need a display
        run_inference(checkpoint_path=args.ckpt, num_episodes=args.infer_episodes, map_type=args.infer_map)


if __name__ == "__main__":
    main()
