from lpr_project.app import build_interface


if __name__ == "__main__":
    demo = build_interface()
    demo.queue(max_size=8).launch(share=True, debug=False)
