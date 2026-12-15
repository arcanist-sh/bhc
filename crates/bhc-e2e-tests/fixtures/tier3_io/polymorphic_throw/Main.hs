-- An exception thrown through a function polymorphic in its exception
-- type (#174): the call passes `Exception`'s (empty) dictionary, and the
-- thrown value keeps its own type, so a typed handler still catches it.
import Control.Exception

data Boom = Boom deriving Show

instance Exception Boom

thr :: Exception e => e -> IO a
thr e = throwIO e

main :: IO ()
main = do
  r1 <- try (thr (userError "b")) :: IO (Either IOException ())
  putStrLn (either (const "io caught") (const "none") r1)
  r2 <- try (thr (ErrorCall "x")) :: IO (Either ErrorCall ())
  putStrLn (either (const "error call caught") (const "none") r2)
  r3 <- try (thr Boom) :: IO (Either Boom ())
  putStrLn (either (const "boom caught") (const "none") r3)
  thr (userError "handled") `catch` \e -> putStrLn ("handler: " ++ show (e :: IOException))
