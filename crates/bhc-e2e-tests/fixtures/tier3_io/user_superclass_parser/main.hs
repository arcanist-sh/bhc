module Main where
import qualified Control.Monad as M
import Control.Applicative
class Commit p where
  commit :: p a -> p a
  adjust :: p a -> (String -> String) -> p a
class (Monad p, Commit p) => Poly p where
  eofP :: p ()
newtype P a = P (String -> Either String (a, String))
run :: P a -> String -> Either String (a, String)
run (P f) = f
instance Functor P where fmap = M.liftM
instance Applicative P where { pure x = P (\s -> Right (x, s)); (<*>) = M.ap }
instance Monad P where P f >>= k = P (\s -> either Left (\(a, r) -> run (k a) r) (f s))
instance Commit P where
  commit p = p
  adjust (P f) g = P (\s -> either (Left . g) Right (f s))
instance Poly P where
  eofP = P (\s -> if null s then Right ((), s) else Left "no eof")
adjustBad :: Poly p => p a -> (String -> String) -> p a
p `adjustBad` f = commit (p `adjust` f)
exactly :: Poly p => Int -> p a -> p [a]
exactly 0 _ = return []
exactly n p = return (:) <*> (p `adjust` (("exp " ++ show n ++ " ") ++)) <*> exactly (n - 1) p
bracket :: Poly p => p a -> p b -> p b
bracket o p = do { o `adjust` ("open " ++); x <- p `adjust` ("first " ++); return x }
lift2 :: Monad m => (a -> b -> r) -> m a -> m b -> m r
lift2 = M.liftM2
main :: IO ()
main = do
  print (fmap fst (run (exactly 2 eofP) ""))
  print (fmap fst (run (adjustBad eofP ("bad " ++)) "x"))
  print (fmap fst (run (bracket (pure 'a') eofP) "x"))
  print (lift2 (+) (Just 1) (Just (2 :: Int)))
  lift2 (++) (pure "a") (pure "b") >>= putStrLn
