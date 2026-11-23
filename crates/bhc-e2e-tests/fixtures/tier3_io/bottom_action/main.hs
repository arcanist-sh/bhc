-- A function or IO action that is bottom throws when it is used; calling it
-- used to read a code pointer through the exception sentinel and crash.
import Control.Exception

newtype Runner a = Runner (Int -> IO a)

run :: Runner a -> Int -> IO a
run (Runner f) = f

broken :: Int -> IO ()
broken = error "broken function"

report :: String -> Either SomeException () -> IO ()
report what r = putStrLn (what ++ ": " ++ either (const "caught") (const "none") r)

main :: IO ()
main = do
  try (broken 1) >>= report "bottom function called"
  try (run (error "no runner") 0) >>= report "bottom function in a newtype"
  try (mask (\restore -> restore (error "no action"))) >>= report "restore of a bottom action"
  try (mask (\restore -> restore (error "no action") `onException` putStrLn "cleanup ran"))
    >>= report "with onException"
  putStrLn "still running"
