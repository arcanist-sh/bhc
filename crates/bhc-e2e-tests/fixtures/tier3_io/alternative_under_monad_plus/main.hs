module Main where

import Control.Applicative
import Control.Monad

-- `Alternative`'s operations where only `MonadPlus` is given.
maybeOne :: MonadPlus m => m a -> m (Maybe a)
maybeOne p = do { r <- optional p; return r }

orElse :: MonadPlus m => m a -> m a -> m a
orElse p q = p <|> q <|> empty

sepBy1 :: MonadPlus m => m a -> m sep -> m [a]
sepBy1 p sep = do
  x <- p
  more <- optional sep
  case more of
    Nothing -> pure [x]
    Just _ -> (x :) <$> sepBy1 p sep

oneOrMore :: MonadPlus m => m a -> m ([a], [a])
oneOrMore p = (,) <$> some p <*> many p

pick :: MonadPlus m => [m a] -> m a
pick = asum'
  where asum' = foldr (<|>) empty

newtype P a = P { runP :: String -> Maybe (a, String) }
instance Functor P where fmap = liftM
instance Applicative P where { pure a = P (\s -> Just (a, s)); (<*>) = ap }
instance Monad P where P g >>= f = P (\s -> g s >>= \(a, r) -> runP (f a) r)
instance Alternative P where
  empty = P (const Nothing)
  P f <|> P g = P (\s -> maybe (g s) Just (f s))
instance MonadPlus P

char :: Char -> P Char
char c = P go
  where go (x : xs) | x == c = Just (c, xs)
        go _ = Nothing

main :: IO ()
main = do
  print (maybeOne [1, 2 :: Int])
  print (maybeOne (Nothing :: Maybe Int), maybeOne (Just 'x'))
  print (orElse Nothing (Just 'b'), orElse [1 :: Int] [2])
  print (pick [Nothing, Just 3, Just (4 :: Int)])
  print (optional (Just 'a'), optional [True])
  print (runP (maybeOne (char 'a')) "ab", runP (maybeOne (char 'a')) "b")
  print (runP (sepBy1 (char 'a') (char ',')) "a,a,ab")
  print (runP (oneOrMore (char 'a')) "aaab")
  print (runP (pick [char 'x', char 'y']) "yz")
  print (fmap fst (runP (fmap (maybe 0 fromEnum) (optional (char 'a'))) "a"))
