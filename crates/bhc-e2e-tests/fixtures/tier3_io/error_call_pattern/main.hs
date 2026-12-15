-- base's `ErrorCall msg` pattern binds the message, and a handler written
-- with it (or typed `ErrorCall`) catches only `ErrorCall`s, under `handle`
-- as under `catch`.
import Control.Exception
import qualified Control.Exception as E

main :: IO ()
main = do
  handle (\(ErrorCall m) -> putStrLn ("error: " ++ m)) (error "boom" >> return ())
  r <- try (evaluate (length [1, error "inner"]))
  case r of
    Left (ErrorCall msg) -> putStrLn ("left " ++ msg)
    Right n -> print (n :: Int)
  r2 <- try (evaluate (error "two" :: Int))
  case r2 of
    Left (E.ErrorCall msg) -> putStrLn ("left " ++ msg)
    Right n -> print n
  catch (throwIO (ErrorCall "thrown")) (\(ErrorCall m) -> putStrLn m)
  (ioError (userError "a") `catch` (\(ErrorCall _) -> putStrLn "wrong a"))
    `catch` (\e -> putStrLn ("ok " ++ show (e :: IOException)))
  handle (\(ErrorCall _) -> putStrLn "wrong b") (ioError (userError "b"))
    `catch` (\e -> putStrLn ("ok " ++ show (e :: IOException)))
  handle (\e -> putStrLn ("wrong c " ++ show (e :: ErrorCall))) (ioError (userError "c"))
    `catch` (\e -> putStrLn ("ok " ++ show (e :: IOException)))
