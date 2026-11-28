-- |
-- Module      : Text.ParserCombinators.ReadP
-- Description : Parser combinators with multiple results
-- License     : BSD-3-Clause
--
-- Part of BHC's base library (BHC-BRIEF-0006, step 4b). A 'ReadP' is a
-- list-of-successes parser: it gives every way its input can be parsed,
-- each with the rest of the input. '+++' is symmetric choice (both
-- alternatives' results), '<++' is left-biased, and 'munch' is greedy, as
-- in base. 'readP_to_S' orders the parses as base's breadth-first parser
-- does: those that consumed less input first.
module Text.ParserCombinators.ReadP
  ( ReadP
  , ReadS
  , get
  , look
  , (+++)
  , (<++)
  , gather
  , pfail
  , eof
  , satisfy
  , char
  , string
  , munch
  , munch1
  , skipSpaces
  , choice
  , count
  , between
  , option
  , optional
  , many
  , many1
  , skipMany
  , skipMany1
  , sepBy
  , sepBy1
  , endBy
  , endBy1
  , chainr
  , chainl
  , chainl1
  , chainr1
  , manyTill
  , readP_to_S
  , readS_to_P
  ) where

import Control.Applicative (Alternative (empty, (<|>)))
import Control.Monad (MonadPlus)
import Data.Char (isSpace)
import Data.List (sortOn)

infixr 5 +++, <++

-- | A parser: from the input to every parse, each with the remaining input.
newtype ReadP a = R (String -> [(a, String)])

run :: ReadP a -> String -> [(a, String)]
run (R f) = f

instance Functor ReadP where
  fmap f (R p) = R (\s -> [(f a, rest) | (a, rest) <- p s])

instance Applicative ReadP where
  pure a = R (\s -> [(a, s)])
  R pf <*> R pa = R (\s -> [(f a, s2) | (f, s1) <- pf s, (a, s2) <- pa s1])

instance Monad ReadP where
  R p >>= k = R (\s -> concat [run (k a) rest | (a, rest) <- p s])

instance MonadFail ReadP where
  fail _ = pfail

instance Alternative ReadP where
  empty = pfail
  (<|>) = (+++)

instance MonadPlus ReadP

-- | Consume one character; fails at the end of the input.
get :: ReadP Char
get = R next
  where
    next [] = []
    next (c : cs) = [(c, cs)]

-- | The rest of the input, without consuming it.
look :: ReadP String
look = R (\s -> [(s, s)])

-- | Symmetric choice: the parses of both.
(+++) :: ReadP a -> ReadP a -> ReadP a
R p +++ R q = R (\s -> p s ++ q s)

-- | Left-biased choice: the right parser only when the left one fails.
(<++) :: ReadP a -> ReadP a -> ReadP a
R p <++ R q = R (\s -> case p s of
  [] -> q s
  rs -> rs)

-- | A parser's result together with the input it consumed.
gather :: ReadP a -> ReadP (String, a)
gather (R p) = R (\s -> [((take (length s - length rest) s, a), rest) | (a, rest) <- p s])

-- | Always fails.
pfail :: ReadP a
pfail = R (const [])

-- | Succeeds only at the end of the input.
eof :: ReadP ()
eof = R end
  where
    end [] = [((), [])]
    end _ = []

-- | One character satisfying the predicate.
satisfy :: (Char -> Bool) -> ReadP Char
satisfy ok = do
  c <- get
  if ok c then return c else pfail

-- | This character.
char :: Char -> ReadP Char
char c = satisfy (== c)

-- | This string.
string :: String -> ReadP String
string want = R (\s -> case stripped want s of
  Just rest -> [(want, rest)]
  Nothing -> [])
  where
    stripped [] rest = Just rest
    stripped (w : ws) (c : cs) | w == c = stripped ws cs
    stripped _ _ = Nothing

-- | The longest prefix whose characters satisfy the predicate (possibly
-- empty); greedy, a single parse.
munch :: (Char -> Bool) -> ReadP String
munch ok = R (\s -> [span ok s])

-- | 'munch', at least one character.
munch1 :: (Char -> Bool) -> ReadP String
munch1 ok = do
  c <- satisfy ok
  cs <- munch ok
  return (c : cs)

-- | Skip white space.
skipSpaces :: ReadP ()
skipSpaces = do
  _ <- munch isSpace
  return ()

-- | The parses of any of the parsers.
choice :: [ReadP a] -> ReadP a
choice [] = pfail
choice [p] = p
choice (p : ps) = p +++ choice ps

-- | Exactly @n@ occurrences.
count :: Int -> ReadP a -> ReadP [a]
count n p = sequence (replicate n p)

-- | @between open close p@ parses @open@, @p@ and @close@, giving @p@'s
-- result.
between :: ReadP open -> ReadP close -> ReadP a -> ReadP a
between open close p = do
  _ <- open
  x <- p
  _ <- close
  return x

-- | @option x p@: @p@, or @x@ without consuming input.
option :: a -> ReadP a -> ReadP a
option x p = p +++ return x

-- | @p@ or nothing.
optional :: ReadP a -> ReadP ()
optional p = (p >> return ()) +++ return ()

-- | Zero or more occurrences, every count.
many :: ReadP a -> ReadP [a]
many p = return [] +++ many1 p

-- | One or more occurrences, every count.
many1 :: ReadP a -> ReadP [a]
many1 p = do
  x <- p
  xs <- many p
  return (x : xs)

skipMany :: ReadP a -> ReadP ()
skipMany p = many p >> return ()

skipMany1 :: ReadP a -> ReadP ()
skipMany1 p = p >> skipMany p

sepBy :: ReadP a -> ReadP sep -> ReadP [a]
sepBy p sep = sepBy1 p sep +++ return []

sepBy1 :: ReadP a -> ReadP sep -> ReadP [a]
sepBy1 p sep = do
  x <- p
  xs <- many (sep >> p)
  return (x : xs)

endBy :: ReadP a -> ReadP sep -> ReadP [a]
endBy p sep = many (do { x <- p; _ <- sep; return x })

endBy1 :: ReadP a -> ReadP sep -> ReadP [a]
endBy1 p sep = many1 (do { x <- p; _ <- sep; return x })

chainr :: ReadP a -> ReadP (a -> a -> a) -> a -> ReadP a
chainr p op x = chainr1 p op +++ return x

chainl :: ReadP a -> ReadP (a -> a -> a) -> a -> ReadP a
chainl p op x = chainl1 p op +++ return x

chainr1 :: ReadP a -> ReadP (a -> a -> a) -> ReadP a
chainr1 p op = scan
  where
    scan = do
      x <- p
      rest x
    rest x = (do { f <- op; y <- scan; return (f x y) }) +++ return x

chainl1 :: ReadP a -> ReadP (a -> a -> a) -> ReadP a
chainl1 p op = p >>= rest
  where
    rest x = (do { f <- op; y <- p; rest (f x y) }) +++ return x

-- | @p@ until @end@ succeeds.
manyTill :: ReadP a -> ReadP end -> ReadP [a]
manyTill p end = scan
  where
    scan = (end >> return []) <++ (do { x <- p; xs <- scan; return (x : xs) })

-- | Run a parser: every parse with its remaining input, those that consumed
-- less first, as base's breadth-first parser gives them.
readP_to_S :: ReadP a -> ReadS a
readP_to_S p s = sortOn (\(_, rest) -> negate (length rest)) (run p s)

-- | A 'ReadS' as a parser.
readS_to_P :: ReadS a -> ReadP a
readS_to_P = R
