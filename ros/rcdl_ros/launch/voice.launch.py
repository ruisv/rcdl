# SPDX-License-Identifier: Apache-2.0
"""A voice assistant: a wake word, one request, an answer spoken back. Every model on the NPU.

    ros2 launch rcdl_ros voice.launch.py models:=models [llm:=qwen3.5-0.8b-w8]
        [wav:=session.wav output_dir:=replies] [device:=default] [playback:=default]

    audio_capture --/audio--> wake_word --/wake_word--> speech_recognizer --/text--> chat
                        \\__________________________________^      |                  |
                                     wake_word --/say ("我在。")   |       /say (the answer, a sentence at a time)
                                                                  v                  v
                                          audio_player <--/speech-- speech_synthesizer

From a microphone (ALSA `device`) to a loudspeaker (`playback`); with `wav:=` a recording
(16 kHz mono) instead, and with `output_dir:=` each spoken reply to a .wav file. While the
loudspeaker plays, the wake word and the recogniser do not listen. Without `llm` the recognised
text is only published (/text); `llm` takes a converted model's directory (docs/LLM.md), or the
address of one served on another board (http://host:8000).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    models, wav, llm = arg("models"), arg("wav"), arg("llm")
    capture = {"device": arg("device")}
    if wav:
        # (a recording starts once the wake word and the recogniser listen, and the chat node, if
        # any, takes requests: its model loads for a few seconds)
        capture.update(file=wav, exit_at_end=True, subscribers=2, wait_for="chat" if llm else "")
    node = lambda exe, params, remaps=(): Node(package="rcdl_ros", executable=exe,  # noqa: E731
                                               name=exe.removesuffix(".py"), parameters=[params],
                                               remappings=list(remaps), output="screen")
    nodes = [
        node("audio_capture.py", capture),
        node("wake_word.py", {"models": models, "reply": arg("ack")}),
        node("speech_recognizer.py", {"models": models, "after_wake_word": True}),
        node("speech_synthesizer.py", {"models": models}),
        node("audio_player.py", {"device": arg("playback"), "output_dir": arg("output_dir")}),
    ]
    if llm:
        where = {"server": llm} if llm.startswith(("http://", "https://")) else {"model": llm}
        nodes.append(node("chat.py", where, [("reply", "say")]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("models", default_value="models", description="the speech models' directory"),
        DeclareLaunchArgument("llm", default_value="", description="a language model's directory, or a server's address"),
        DeclareLaunchArgument("wav", default_value="", description="a 16 kHz mono recording instead of the microphone"),
        DeclareLaunchArgument("output_dir", default_value="", description="write the replies here instead of playing them"),
        DeclareLaunchArgument("device", default_value="default", description="the ALSA capture device"),
        DeclareLaunchArgument("playback", default_value="default", description="the ALSA playback device"),
        DeclareLaunchArgument("ack", default_value="我在。", description="said when the wake word is heard"),
        OpaqueFunction(function=_nodes),
    ])
