-- A library function bhc does not implement yet. It compiled with a warning
-- and aborted when reached; a program that compiles must not reach such an
-- abort (#99).
import System.Process (readProcess)

main :: IO ()
main = readProcess "echo" ["a"] "" >>= putStr
