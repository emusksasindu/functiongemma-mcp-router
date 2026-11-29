from functiongemma_mcp.parse import extract_tool_calls


def test_extract_single_call():
    text = (
        "<start_function_call>call:get_current_weather"
        "{location:<escape>Tokyo, Japan<escape>}<end_function_call>"
    )
    calls = extract_tool_calls(text)
    assert calls == [{"name": "get_current_weather", "arguments": {"location": "Tokyo, Japan"}}]
