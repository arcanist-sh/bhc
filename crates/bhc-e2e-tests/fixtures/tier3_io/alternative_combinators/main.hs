module Main where
import Control.Applicative
import Data.Char
sepB1 :: Alternative m => m a -> m b -> m [a]
sepB1 p sep = liftA2 (:) p (many (sep *> p))
endB :: Alternative m => m a -> m b -> m [a]
endB p sep = many (p <* sep)
someT :: Alternative m => m a -> m (Maybe a, [a])
someT p = liftA2 (,) (optional p) (some p)
newtype P a = P { run :: String -> Maybe (a, String) }
instance Functor P where fmap f (P g) = P (fmap (\(a, r) -> (f a, r)) . g)
instance Applicative P where
  pure x = P (\s -> Just (x, s))
  P f <*> P g = P (\s -> case f s of { Nothing -> Nothing; Just (h, r) -> case g r of { Nothing -> Nothing; Just (a, t) -> Just (h a, t) } })
instance Alternative P where
  empty = P (const Nothing)
  P f <|> P g = P (\s -> maybe (g s) Just (f s))
sat :: (Char -> Bool) -> P Char
sat p = P (\s -> case s of { (c : cs) | p c -> Just (c, cs); _ -> Nothing })
main :: IO ()
main = do
  print (run (sepB1 (sat isDigit) (sat (== ','))) "1,2,3;")
  print (run (endB (sat isDigit) (sat (== ';'))) "1;2;3")
  print (run (someT (sat isAlpha)) "abc")
