from .training.train_sequence import main, predict_scores, resolve_device, train

__all__ = ["resolve_device", "predict_scores", "train", "main"]

if __name__ == "__main__":
    main()
