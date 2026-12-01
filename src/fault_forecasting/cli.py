"""Dispatch the `*-v3` subcommands of main.py."""


def dispatch(args):
    if args.command == "prepare-v3":
        from .prepare import prepare

        print(prepare(args.output, args.offline, args.refresh_afad))
    elif args.command == "train-v3":
        from .experiment import train

        print(train(args.prepared, args.output, args.simulations, args.years))
    elif args.command == "evaluate-v3":
        from .diagnostics import diagnostics
        from .experiment import evaluate
        from .robustness import robustness

        evaluate(args.run)
        robustness(args.run)
        diagnostics(args.run)
        print("Evaluation, robustness and diagnostic results saved")
    elif args.command == "predict-v3":
        from .predict import predict

        print(predict(args.run, args.date, args.prepared, args.simulations, args.mode))
    elif args.command == "report-v3":
        from .report import report

        print(report(args.run, args.output))
