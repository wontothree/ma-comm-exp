
"""
Entry point:
    python main.py --mode train
    python main.py --mode infer
    python main.py --mode both

In both mode:
    1. Train the policy.
    2. Load the best checkpoint.
    3. Evaluate on every map type.
    4. Save one GIF per map.
"""

import argparse
import os

from train import live_train_and_visualize


MAP_TYPES = [
    "random",
    "open",
    "pillars",
    "four_rooms",
    "corridor_rooms",
]


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Drone Exploration Training & Inference"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["train", "infer", "both"],
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=600,
        help="Number of training episodes",
    )

    parser.add_argument(
        "--infer_episodes",
        type=int,
        default=1,
        help="Number of inference episodes per map",
    )

    parser.add_argument(
        "--ckpt",
        type=str,
        default="checkpoints/best_drone_policy.pt",
        help="Best policy checkpoint",
    )

    parser.add_argument(
        "--map_type",
        type=str,
        default="random",
        choices=MAP_TYPES,
        help="Map used for training",
    )

    parser.add_argument(
        "--infer_map",
        type=str,
        default=None,
        choices=MAP_TYPES,
        help="Evaluate only this map (default: all maps)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--no_render",
        action="store_true",
        help="Disable GUI during training",
    )

    args = parser.parse_args()

    # ==========================================
    # 1. TRAINING
    # ==========================================

    if args.mode in ("train", "both"):

        print("\n" + "=" * 60)
        print("STARTING TRAINING")
        print("=" * 60)

        live_train_and_visualize(
            total_episodes=args.episodes,
            save_dir="checkpoints",
            render=not args.no_render,
            map_type=args.map_type,
            seed=args.seed,
        )

    # ==========================================
    # 2. INFERENCE
    # ==========================================

    if args.mode in ("infer", "both"):

        from infer import run_inference

        if not os.path.exists(args.ckpt):
            raise FileNotFoundError(
                f"Checkpoint not found: {args.ckpt}"
            )

        # Evaluate all maps unless a specific map is provided.
        maps_to_evaluate = (
            [args.infer_map]
            if args.infer_map is not None
            else MAP_TYPES
        )

        print("\n" + "=" * 60)
        print("EVALUATING BEST POLICY")
        print("=" * 60)

        print(f"Checkpoint: {args.ckpt}")
        print(f"Inference episodes per map: {args.infer_episodes}")

        for map_type in maps_to_evaluate:

            print("\n" + "-" * 60)
            print(f"MAP: {map_type}")
            print("-" * 60)

            gif_dir = os.path.join(
                "checkpoints",
                "best_gifs",
            )

            os.makedirs(gif_dir, exist_ok=True)

            run_inference(
                checkpoint_path=args.ckpt,
                num_episodes=args.infer_episodes,
                map_type=map_type,
                save_gif=True,
                gif_path=os.path.join(
                    gif_dir,
                    f"{map_type}.gif",
                ),
            )

        print("\n" + "=" * 60)
        print("ALL INFERENCE RUNS COMPLETED")
        print("GIFs saved in: checkpoints/best_gifs/")
        print("=" * 60)


if __name__ == "__main__":
    main()