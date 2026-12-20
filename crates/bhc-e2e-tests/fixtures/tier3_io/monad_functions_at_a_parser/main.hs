module Main where
import Control.Applicative
import Control.Monad
import Data.Functor
import Data.Foldable
import Data.Traversable
newtype P a = P { runP :: String -> Maybe (a, String) }
instance Functor P where fmap f (P g) = P (\s -> fmap (\(a, r) -> (f a, r)) (g s))
instance Applicative P where
  pure a = P (\s -> Just (a, s))
  P f <*> P g = P (\s -> case f s of { Nothing -> Nothing; Just (h, r) -> case g r of { Nothing -> Nothing; Just (a, t) -> Just (h a, t) } })
instance Monad P where P g >>= f = P (\s -> case g s of { Nothing -> Nothing; Just (a, r) -> runP (f a) r })
instance Alternative P where { empty = P (const Nothing); P f <|> P g = P (\s -> maybe (g s) Just (f s)) }
instance MonadPlus P
item :: P Char
item = P (\s -> case s of { [] -> Nothing; (c : cs) -> Just (c, cs) })
t :: Show a => String -> P a -> IO ()
t n p = putStrLn (n ++ " " ++ show (runP p "abcdef"))
main :: IO ()
main = do
  t "0" (zipWithM (\a _ -> (,) a <$> item) "xy" "zw")
  t "1" (foldM (\a x -> (: a) <$> item) "" "xy")
  t "2" (filterM (\x -> (== x) <$> item) "ax")
  t "3" (mfilter (== 'a') item)
  t "4" (some (mfilter (< 'd') item))
  t "6" (foldM_ (\_ _ -> item) 'q' "xy")
  t "8" (zipWithM_ (\_ _ -> item) "xy" "zw")
  t "9" (guard False *> item)
  t "10" ((item <* guard True) <|> pure 'z')
  t "11" (void item *> many item)
  t "12" (sequenceA [item, item] <* item)
  t "13" (fmap (:[]) item <* item <* item)
  t "14" (item <|> item <* item)
  t "15" (foldr (\x acc -> (:) <$> x <*> acc) (pure []) [item, item])
