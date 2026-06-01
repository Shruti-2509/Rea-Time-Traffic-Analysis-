import streamlit as st

from src.camera_input import CameraInput
from src.config import DATABASE_PATH, DEFAULT_SOURCES
from src.dashboard import TrafficDashboard


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Traffic Analysis",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "dashboard" not in st.session_state:
        st.session_state.dashboard = TrafficDashboard(
            sources=DEFAULT_SOURCES,
            database_path=DATABASE_PATH,
        )

    if "camera" not in st.session_state or st.session_state.camera is None:
        try:
            st.session_state.camera = CameraInput(DEFAULT_SOURCES, resize_width=640, resize_height=360)
        except RuntimeError as exc:
            st.error(f"Unable to open one or more traffic sources: {exc}")
            return

    dashboard = st.session_state.dashboard
    camera = st.session_state.camera

    try:
        dashboard.render(camera)
    except RuntimeError as exc:
        st.error(f"Unable to read from traffic source: {exc}")


if __name__ == "__main__":
    main()
