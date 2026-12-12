# Patches the fetched IXWebSocket sources. Run as:
#   cmake -DIX_SOURCE_DIR=<ixwebsocket-src> -P patch_ixwebsocket.cmake
#
# IXWebSocket sets SO_REUSEADDR on its listening socket. On Windows that option lets any
# other process bind the same live port and intercept connections, so the listener must
# use SO_EXCLUSIVEADDRUSE there. POSIX keeps SO_REUSEADDR (it only allows TIME_WAIT reuse).
# Idempotent; fails loudly if upstream changes the code this expects to find.
if(NOT IX_SOURCE_DIR)
    message(FATAL_ERROR "IX_SOURCE_DIR is required")
endif()

set(target_file "${IX_SOURCE_DIR}/ixwebsocket/IXSocketServer.cpp")
file(READ "${target_file}" content)

if(content MATCHES "SUBQ_SERVER_BIND_OPT")
    return()
endif()

set(needle "SO_REUSEADDR, (char*) &enable")
string(FIND "${content}" "${needle}" needle_pos)
string(FIND "${content}" "namespace ix" namespace_pos)
if(needle_pos EQUAL -1 OR namespace_pos EQUAL -1)
    message(FATAL_ERROR "IXSocketServer.cpp no longer matches the expected layout; "
                        "review cmake/patch_ixwebsocket.cmake against the pinned IXWebSocket version.")
endif()

string(REPLACE "${needle}" "SUBQ_SERVER_BIND_OPT, (char*) &enable" content "${content}")

set(macro_block "#ifdef _WIN32\n#define SUBQ_SERVER_BIND_OPT SO_EXCLUSIVEADDRUSE\n#else\n#define SUBQ_SERVER_BIND_OPT SO_REUSEADDR\n#endif\n\n")
string(FIND "${content}" "namespace ix" namespace_pos)
string(SUBSTRING "${content}" 0 ${namespace_pos} head)
string(SUBSTRING "${content}" ${namespace_pos} -1 tail)
file(WRITE "${target_file}" "${head}${macro_block}${tail}")
message(STATUS "Patched IXWebSocket listener for exclusive bind: ${target_file}")
