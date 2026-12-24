SELECT COUNT(*) FROM comments as c, postHistory as ph, users as u WHERE c.UserId = u.Id AND ph.UserId = u.Id AND u.DownVotes>=0 AND u.Reputation>=101 AND u.Reputation<=103 AND u.Views<=0;
